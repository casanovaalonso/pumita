# Local chat API example

This example sends two turns to the local OpenAI-compatible chat endpoint.
First set up the kit, install a Qwen4 pack and check the engine as described in
[Windows setup](pumita-windows.md). See [models and verification](pumita-models.md)
for the official names, local packs and the differences between integrity,
load and regression checks.

From the extracted kit directory, leave the server running in one PowerShell
window:

```powershell
./pumita.cmd serve --port 8081
```

In a second window, from the same directory, run the included
[Python example](../examples/chat.py):

```powershell
./.venv/Scripts/python.exe examples/chat.py
```

If port 8081 is occupied, choose a free port and use it in both windows.
For port 8082, start the server in the first window.

```powershell
./pumita.cmd serve --port 8082
```

Run the client in the second window.

```powershell
./.venv/Scripts/python.exe examples/chat.py --port 8082
```

The client connects only to `127.0.0.1`. It ignores proxies and refuses
redirects. It uses Python's standard library and does not
require an API key for the default local server.

The example checks `/v1/models` for `qwen4`, requests a non-streaming answer
from `/v1/chat/completions`, then sends the user message, assistant reply and a
follow-up message in a streaming request to the same endpoint. It prints
content as SSE chunks arrive and requires both a valid finish reason and the
`[DONE]` marker. The server does not retain this example's conversation:
the client explicitly sends the history on the second request.

Each answer requests at most 128 generated tokens. A `length` finish reason is
reported because it can mean the token or context limit was reached; it does
not establish a complete answer. The example limits a JSON response or SSE
stream to 1 MiB, an SSE line to 64 KiB, and waits up to 180 seconds for each
socket operation. HTTP errors, malformed replies, server error events and an
unfinished stream cause a nonzero exit. These checks do not verify model
quality or replace `pumita verify`.

If the client cannot connect, check that `serve` is still running, that both
windows use the same port and that the model was installed. Stop the server
with Ctrl+C when finished. Do not expose this unauthenticated loopback service
to a network without adding appropriate access controls.
