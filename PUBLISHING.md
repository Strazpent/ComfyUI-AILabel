# Publishing checklist (not part of the plugin)

Everything here is ready except the steps only the owner can do.

1. Create a public GitHub repository named `ComfyUI-AILabel` under Strazpent and
   push this folder to it.
2. Create a free publisher account on the Comfy Registry (https://registry.comfy.org).
   Choose `strazpent` as the publisher ID, or change `PublisherId` in
   `pyproject.toml` to match whatever you pick. It can't be changed later.
3. Placeholders are already filled in for GitHub user Strazpent.
4. On the registry, create a publishing API key. In the GitHub repository's
   settings, add it as a repository secret named `REGISTRY_ACCESS_TOKEN`.
5. Push to `main`. The "Publish to Comfy registry" workflow runs whenever
   `pyproject.toml` changes, and the plugin then shows in ComfyUI-Manager.
   Bump `version` in `pyproject.toml` for every new release.

It has been run in ComfyUI 0.48.0 already. To try it on your own machine: copy the folder into
`ComfyUI/custom_nodes/`, install `requirements.txt`, restart, and run
Load Image > AI Label: Mark Image > AI Label: Save with Credentials.
A screenshot of that workflow is worth adding to the README.
