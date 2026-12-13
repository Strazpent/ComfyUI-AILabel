# ComfyUI-AILabel (prototype)

[![Support on Ko-fi](https://img.shields.io/badge/Support-Ko--fi-FF5E5B?logo=ko-fi&logoColor=white)](https://ko-fi.com/strazpent)

Three ComfyUI nodes that label AI-made pictures so they can be recognised
later, even after re-saving, resizing or cropping. Built on the `ailabel` kit
(bundled in the `ailabel/` folder here).

> Prototype. Not legal advice, and using it does not by itself make anything
> compliant with the EU AI Act or any other law.

## Why

Since August 2, 2026, the EU AI Act (Article 50) asks providers of AI image
tools to mark their output so machines can detect it. The EU code of practice
suggests stacking methods, because each one fails in a different way. These
nodes add a signed record inside the file plus hidden marks in the pixels that
outlive the record when apps strip it.

## Nodes (menu: Add Node > AI label)

| Node | What it does |
|---|---|
| **AI Label: Mark Image** | Hides the same 64-bit code twice in each picture: a whole-picture mark (survives compression and heavy shrinking) and a repeating mark (survives crops). Can also draw a small visible "AI-generated" badge. Outputs the pictures and their content IDs. |
| **AI Label: Save with Credentials** | Saves to ComfyUI's output folder as PNG, JPEG or WebP. With a certificate and key it adds signed Content Credentials (C2PA) saying the picture was made by AI, which model, and its content ID. PNGs keep the ComfyUI workflow, like the built-in Save Image node. Can also write a fingerprint log. |
| **AI Label: Check Image** | Reads the hidden marks and reports "AI label found" with the content ID, or "no AI label found". ComfyUI drops file metadata when it loads a picture, so this node reads the hidden marks only; use `python -m ailabel check file.png` to read Content Credentials too. |

Typical workflow: `KSampler > VAE Decode > AI Label: Mark Image > AI Label: Save with Credentials`,
with the `content_ids` output connected to the save node.

## Install

From ComfyUI-Manager: search for "AI Image Label" (once it is listed).

By hand:

1. Copy the `ComfyUI-AILabel` folder into `ComfyUI/custom_nodes/`.
2. In ComfyUI's Python environment: `pip install -r custom_nodes/ComfyUI-AILabel/requirements.txt`
   (`c2pa-python` is only needed for Content Credentials; the hidden marks work without it).
3. Restart ComfyUI.

## Settings worth knowing

- **key**: the secret that decides the hidden pattern. Leave empty to use the
  `AILABEL_KEY` environment variable, or the shared demo key. Anyone with the
  key can read the mark, and could also forge or erase it, so a real service
  gives each customer their own.
- **mark_strength / crop_mark_strength**: higher is tougher but less invisible.
  At the defaults, quality stays around 38 to 42 dB PSNR; zoomed in, flat areas
  can show a very faint grain. Set crop_mark_strength to 0 to turn the
  repeating mark off.
- **certificate_chain / private_key**: file paths (PEM). Leave empty to save
  without Content Credentials. Test certificates show as "untrusted"; real use
  needs a certificate from a C2PA-listed issuer.

## Tested

`pytest tests` loads the node folder the way ComfyUI does, with a stand-in for
ComfyUI's file-path helper. Tested on 512, 1024 and 832x1216 pictures:
- marked pictures read back with the right content ID, also after ComfyUI's
  own Save Image (which rounds colours slightly differently) and after cropping;
- PNG, JPEG and WebP saves carry intact Content Credentials with the model and
  content ID, and PNGs keep the workflow;
- unmarked pictures read as "no AI label found";
- the nodes load and mark without `c2pa-python` installed.

Also run inside ComfyUI 0.48.0 (frontend 1.61.17, CPU): the three nodes load
with no errors, a Load Image > Mark > Save workflow runs, the saved PNG and
JPEG carry intact Content Credentials and keep the workflow, and pictures
loaded back and cropped with ComfyUI's Image Crop node still read the right
content ID, including copies saved by the built-in Save Image node.

Known limits: rotation erases both hidden marks. On 512 px pictures, crops that
keep less than about 60% of each side often lose the mark on flat, simple art;
on 1024 px pictures crops down to about a third of each side still read.

## Support

AI Image Label is free and open source. If it helps you, you can support it at [ko-fi.com/strazpent](https://ko-fi.com/strazpent).

## License

MIT. See `LICENSE`.
