---
description: wiki に取り込んだ PDF を、ページと出典付きで検索する。
argument-hint: "<質問>"
---

対象は wiki MCP の `resolve_target` で決める。プロジェクトルートの絶対パスを `start`、利用者の指定・プロジェクトの指示・グローバルな指示から得た候補を `candidates` の `explicit`・`project`・`global` にそれぞれ `wiki` の絶対パスとして渡す。判明した `scope` も渡す。ツールが使えなければ、wiki の `info-hive` スキルの `references/command-target.md` にある CLI を使う。`ready` の `wiki` を RAG に渡す。対象の確認に失敗したときは診断を示して止まる。

`rag` MCP サーバーの `search` を、`wiki_root=<WIKI_ROOT の絶対パス>`、`query=$ARGUMENTS` で呼ぶ。
検索結果の本文を根拠に日本語で答える。回答の根拠に採用した `chunk_id` と、`search` が返した `results` の出典欄（`citation_proof` を含む）を、同じ `wiki_root` で `format_search_citations` に渡す。複数の検索を使ったら `results` をつなぐ。返った `citation` を回答に載せる。照合エラーのときは同じ接続の検索結果を確認する。接続を開き直した場合は検索からやり直す。結果にない事実を補わず、根拠が足りなければ追加の検索を行う。回答の生成は Claude Code が行う。
