import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import { DatabaseSync } from 'node:sqlite';
import { indexTerms, rankMemoryRows } from './retrieval-ranking.mjs';

// Mirrored verbatim from the Next product revision identified by product_memory_store_sha256 in measurement.json.
function memoryOptOut(text) {
  const normalized = text.normalize('NFKC').replace(/[’‘]/g, "'");
  return /(?:\boff[\s-]+the[\s-]+record\b|\b(?:just|only)\s+this\s+time\b|\b(?:do\s+not|don't|never|must\s+not|should\s+not)\s+(?:(?:ever|automatically)\s+)*(?:remember|save|store|record|retain|memorize|log|keep)\b|\b(?:don't|do not|never)\s+(?:add|put|write)\b[^.!?\n]{0,80}\b(?:memory|memories)\b|(?:仅(?:限)?|只(?:限)?)\s*(?:这|本|此)\s*次|不留(?:下)?(?:任何)?(?:记录|痕迹)|(?:不要|别|请勿|切勿|不得|禁止|不必|不需要|不想让你)\s*(?:再|长期|自动|替我|帮我|把[^。！？\n]{0,40})*\s*(?:记(?:住|录|忆|下来)|保存|存储|留存|留下|写入|加入))/iu.test(normalized);
}

function sleepSafe(text) {
  const secret = /(?:api[-_ ]?key|access[-_ ]?token|password|passcode|verification code|\botp\b|验证码|密码|密钥|令牌|sk-[a-z\d]{10,}|gh[pousr]_[a-z\d]{10,}|\b\d{6,8}\b)/iu;
  return !secret.test(text.normalize('NFKC')) && !memoryOptOut(text);
}

// Quote an exact span from a selected archive. Preserve offsets into the
// immutable original so a reader can reopen and verify the surrounding turn.
function quotePassage(text, queryTerms) {
  const size = 640, stride = 420;
  if (text.length <= size) return null;
  let bestScore = -1, bestStart = 0, bestEnd = 0;
  for (let offset = 0; offset < text.length; offset += stride) {
    let start = Math.min(offset, text.length - size);
    let end = start + size;
    if (/^[\uDC00-\uDFFF]$/u.test(text[start])) start++;
    if (end < text.length && /^[\uDC00-\uDFFF]$/u.test(text[end])) end--;
    const terms = indexTerms(text.slice(start, end));
    let score = 0;
    for (const term of queryTerms) {
      if (terms.has(term)) score += Math.min(8, term.length);
    }
    if (score > bestScore) { bestScore = score; bestStart = start; bestEnd = end; }
    if (offset >= text.length - size) break;
  }
  return {text: text.slice(bestStart, bestEnd), start: bestStart, end: bestEnd};
}

const validId = value => typeof value === 'string' && value.length > 0 && value.length <= 256;
const validTime = value => Number.isSafeInteger(value) && value >= 0;
const fileKind = 0x4c4e5841;

// A local archive is a separate, opt-in memory source. A quoted assistant turn
// never acquires a live delivery receipt or becomes a user preference.
export class MemoryStore {
  #db;

  constructor(filename) {
    this.#db = new DatabaseSync(filename);
    try {
      const kind = this.#db.prepare('PRAGMA application_id').get().application_id;
      if (kind !== fileKind && (kind || this.#db.prepare("SELECT 1 FROM sqlite_schema LIMIT 1").get())) {
        throw Error('Not a Next transcript archive');
      }
      this.#db.exec(`PRAGMA busy_timeout=5000; PRAGMA secure_delete=ON; PRAGMA foreign_keys=ON;
        BEGIN IMMEDIATE;
        PRAGMA application_id=${fileKind};
        CREATE TABLE IF NOT EXISTS workspaces(id TEXT PRIMARY KEY, enabled INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL REFERENCES workspaces(id),
          digest TEXT NOT NULL, message_count INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS messages(session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
          position INTEGER NOT NULL, original TEXT NOT NULL, PRIMARY KEY(session_id,position));
        CREATE TABLE IF NOT EXISTS terms(workspace_id TEXT NOT NULL, term TEXT NOT NULL, session_id TEXT NOT NULL,
          position INTEGER NOT NULL, PRIMARY KEY(workspace_id,term,session_id,position),
          FOREIGN KEY(session_id,position) REFERENCES messages(session_id,position) ON DELETE CASCADE) WITHOUT ROWID;
        CREATE INDEX IF NOT EXISTS terms_message ON terms(session_id,position); COMMIT;`);
    } catch (error) { this.#db.close(); throw error; }
  }

  setMemoryEnabled(workspaceId, enabled) {
    assert.ok(validId(workspaceId) && typeof enabled === 'boolean','Invalid workspace or consent flag');
    this.#db.prepare('INSERT INTO workspaces VALUES(?,?) ON CONFLICT(id) DO UPDATE SET enabled=excluded.enabled')
      .run(workspaceId, Number(enabled));
  }

  enableNewWorkspace(workspaceId) {
    assert.ok(validId(workspaceId),'Invalid workspace');
    this.#db.prepare('INSERT OR IGNORE INTO workspaces VALUES(?,1)').run(workspaceId);
  }

  importArchivedTranscript({id,workspaceId,updatedAt,messages}) {
    assert.ok(validId(id) && validId(workspaceId) && validTime(updatedAt) && Array.isArray(messages) && messages.length <= 10000,'Invalid transcript');
    this.#db.exec('BEGIN IMMEDIATE');
    try {
      assert.ok(this.#db.prepare('SELECT enabled FROM workspaces WHERE id=?').get(workspaceId)?.enabled, 'MEMORY_DISABLED');
      const digest=createHash('sha256');
      const seen=new Set();
      let bytes=0;
      for (const {id:mid,role,text,at} of messages) {
        assert.ok(validId(mid) && !seen.has(mid) && ['user','assistant'].includes(role) && typeof text==='string' && validTime(at),'Invalid message');
        seen.add(mid);
        bytes+=Buffer.byteLength(text);
        assert.ok(bytes<=40*1024*1024,'Transcript exceeds size limit');
        digest.update(JSON.stringify([mid,role,text,at])+'\n');
      }
      const hash=digest.digest('hex');
      const prior=this.#db.prepare('SELECT * FROM sessions WHERE id=?').get(id);
      if (prior) {
        assert.ok(prior.workspace_id===workspaceId && prior.digest===hash,'Conflicting archive identity');
      } else {
        this.#db.prepare('INSERT INTO sessions VALUES(?,?,?,?)').run(id,workspaceId,hash,messages.length);
        const put=this.#db.prepare('INSERT INTO messages VALUES(?,?,?)');
        const post=this.#db.prepare('INSERT INTO terms VALUES(?,?,?,?)');
        let parentId=null;
        for (const [position, input] of messages.entries()) {
          const {id:mid,role,text,at}=input;
          const allowed=text.trim() && sleepSafe(text) && (role==='user' || parentId!==null);
          if (allowed) {
            const original={id:mid,role,text,at};
            if (role==='assistant') original.parentMessageId=parentId;
            put.run(id,position,JSON.stringify(original));
            for (const term of indexTerms(text)) post.run(workspaceId,term,id,position);
          }
          parentId = allowed && role==='user' ? mid : null;
        }
      }
      this.#db.exec('COMMIT');
      return {messageCount:messages.length};
    } catch (error) { this.#db.exec('ROLLBACK'); throw error; }
  }

  listSessions(workspaceId) {
    return this.#db.prepare('SELECT id FROM sessions WHERE workspace_id=? ORDER BY id').all(workspaceId);
  }

  forget(workspaceId,sessionId) {
    return this.#db.prepare('DELETE FROM sessions WHERE workspace_id=? AND id=?').run(workspaceId,sessionId).changes===1;
  }

  retrieve({workspaceId,question,maxChars=24000,excludeSessionId}) {
    assert.ok(validId(workspaceId) && typeof question==='string' && question.length<=32768 && validTime(maxChars) && maxChars<=240000,'Invalid query');
    this.#db.exec('BEGIN');
    try {
      const sources=[];
      if (this.#db.prepare('SELECT enabled FROM workspaces WHERE id=?').get(workspaceId)?.enabled && maxChars) {
        const terms=[...indexTerms(question)];
        const rows=rankMemoryRows(this.#db,{workspaceId,excludeSessionId,terms,question});
        let used=0;
        for (const row of rows) {
          const {id:messageId,role,text,at,parentMessageId}=JSON.parse(row.original);
          const source={sessionId:row.session_id,messageId,role,text,at,position:row.position,score:row.score,origin:'imported-transcript'};
          if (parentMessageId) source.parentMessageId=parentMessageId;
          const excerpt=quotePassage(text,terms);
          if (excerpt) Object.assign(source,excerpt);
          const cost=JSON.stringify(source).length+Number(sources.length>0);
          if (used+cost>maxChars) continue;
          sources.push(source);
          used+=cost;
          if (sources.length===64) break;
        }
      }
      this.#db.exec('COMMIT');
      return {sources};
    } catch (error) { this.#db.exec('ROLLBACK'); throw error; }
  }

  close() { this.#db.close(); }
}
