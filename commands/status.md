---
description: PDF の索引件数と、失敗・中断した取り込みを確認する。
---

対象は wiki MCP の `resolve_target` で決める。プロジェクトルートの絶対パスを `start`、利用者の指定・プロジェクトの指示・グローバルな指示から得た候補を `candidates` の `explicit`・`project`・`global` にそれぞれ `wiki` の絶対パスとして渡す。判明した `scope` も渡す。ツールが使えなければ、wiki の `info-hive` スキルの `references/command-target.md` にある CLI を使う。`ready` の `wiki` を RAG に渡す。対象の確認に失敗したときは診断を示して止まる。

`rag` MCP サーバーの `status` に `wiki_root` を渡し、返った `report` を示す。再試行やキャンセルを求められた場合は該当ジョブの `job_id` を使う。失敗理由が解消したジョブは `retry_job(wiki_root, job_id)` で再試行する。キャンセルには `cancel_job` を使い、`cancellation_accepted` を確認する。公開開始後はキャンセルの受付結果が偽になる。キャンセル済みのジョブを再開するときは明示的に再試行する。旧データの削除は、利用者が明示的に依頼したときに別の操作として扱う。
