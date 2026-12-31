### Building and running your application

Create a `.env` file in the project directory and configure chat with
`AI_API_KEY`, `AI_BASE_URL`, and `AI_CHAT_MODEL`. Configure embeddings
separately with `AI_EMBEDDINGS_BASE_URL`, `AI_EMBEDDINGS_API_KEY`, and
`AI_EMBEDDING_MODEL` for an optional embeddings API fallback. Ollama is tried
first for both chat and embeddings; embeddings then fall back to the configured
API and finally the optional local model.

Inside Docker, set `OLLAMA_BASE_URL=http://host.docker.internal:11434`;
`localhost` inside the container points to the container, not the host.
Configure `AI_EMBEDDINGS_BASE_URL_DOCKER` only if you want a separate
OpenAI-compatible embeddings API fallback. Leave `AI_API_KEY` empty to disable
the optional cloud chat fallback.

When you're ready, start your application by running:
`docker compose up --build`.

Your application will be available at http://localhost:8000.

### Deploying your application to the cloud

First, build your image, e.g.: `docker build -t myapp .`.
If your cloud uses a different CPU architecture than your development
machine (e.g., you are on a Mac M1 and your cloud provider is amd64),
you'll want to build the image for that platform, e.g.:
`docker build --platform=linux/amd64 -t myapp .`.

Then, push it to your registry, e.g. `docker push myregistry.com/myapp`.

Consult Docker's [getting started](https://docs.docker.com/go/get-started-sharing/)
docs for more detail on building and pushing.

### References
* [Docker's Python guide](https://docs.docker.com/language/python/)