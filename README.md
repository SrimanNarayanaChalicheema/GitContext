# GitContext

Ask where a feature lives or why it changed. GitContext retrieves code, README
sections, and commit diffs, then answers with repository-relative file paths,
full commit hashes, and line ranges for source excerpts. GitHub repositories
also get links to the exact snapshot or commit.

## Setup

Install Git, Python 3.12 or later, and `uv`. The default model endpoint is local
Ollama. With Ollama running, pull the two models and index a repository.

```sh
ollama pull nomic-embed-text
ollama pull qwen2.5-coder:3b
uv run gitcontext index /path/to/repo
uv run gitcontext ask "Where is login handled?"
uv run gitcontext chat
```

For a public GitHub repository, pass its HTTPS URL to `index`. For a private
repository, index an existing authorized local clone. Submit a blank line to
leave the interactive chat.

```sh
uv run gitcontext index https://github.com/OWNER/REPO --index example --history 100
uv run gitcontext ask --index example "Why was the login handler changed?"
```

Indexing reads committed files at `HEAD`, along with the latest 50 reachable
commits by default. Set `--history 0` to index the current snapshot alone.
Reindex after pulling or committing to refresh an index. Supported code includes
Python, JavaScript, TypeScript, Go, Rust, Java, C#, C, C++, Ruby, PHP, Kotlin,
Swift, and shell. GitContext uses syntax trees for functions, classes, and
methods. The snapshot also indexes other committed UTF-8 text files up to
256 KB, including files without extensions. The history index uses commit
messages and textual diff hunks.

Qdrant runs in-process and persists under `.gitcontext/qdrant` in the current
directory. Run commands from the same directory or supply `--db` or
`GITCONTEXT_DB` to share a location. Use a different `--index` per repository.
Search combines dense embeddings and keyword vectors, with extra weight for
adjacent terms such as words in an error message.

To use another OpenAI-compatible endpoint, set `GITCONTEXT_MODEL_URL` to its
base URL, including `/v1` where applicable, and set `GITCONTEXT_EMBEDDING_MODEL`
and `GITCONTEXT_CHAT_MODEL`. Set `GITCONTEXT_MODEL_API_KEY` if required. Reindex
when changing embedding models or providers. A remote endpoint receives chunk
texts during indexing and evidence excerpts during answering and evaluation.
See [Ollama API compatibility](https://docs.ollama.com/api/openai-compatibility)
and [Qdrant local mode](https://github.com/qdrant/qdrant-client#local-mode).

## Evaluate

Create a JSON Lines dataset with one question, its expected file paths, and a
reference answer per line. Use paths relative to the repository root with `/`
separators. For example, when evaluating a repository with this fixture:

```json
{"question":"Where is login validated?","expected_files":["src/auth.py"],"reference_answer":"The validate_login function in src/auth.py validates the credentials."}
```

```sh
uv run gitcontext evaluate questions.jsonl --index example
```

The report includes per-question results, mean Recall@5 over up to five distinct
files, model-judged answer accuracy against the reference answers, and p50/p95
response latency in milliseconds. Latency includes retrieval and answer
generation. The grading call runs separately from the timed response.
