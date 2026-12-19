# Brain MRI Classifier — single Vercel project

This version runs the polished **React + Vite frontend** and the **PyTorch + FastAPI inference function** in one Vercel project at the same URL. Your trained `.pth` checkpoint is included in `models/`. The API routes are `/api/predict` and `/api/health`; uploads are processed in memory and not stored by the application.

## Run locally

Use Python 3.12 and Node.js 20+. In the project root, open two terminals:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn local:app --host 127.0.0.1 --port 8000
```

```bash
npm ci
npm run dev
```

Open `http://localhost:5173`; the Vite development proxy sends `/api` requests to the local Python server. `npm run build` makes the frontend production build.

## Deploy as one Vercel project

1. Install Git LFS and run `git lfs install` before committing: `.gitattributes` tracks the included `.pth` checkpoint. Push **this entire folder as the repository root** to a GitHub repository. A browser upload to GitHub is not suitable for the 94 MB checkpoint; use Git/LFS locally.
2. Import the repo in Vercel. Use **Root Directory `.`**, **Framework Preset Vite**, **Build Command `npm run build`**, **Output Directory `dist`**. Ensure Git LFS support is **on** in Vercel **Project Settings → Git**, then redeploy if you had to turn it on.
3. In **Project Settings → Functions**, enable **Fluid compute** and **Active CPU**. In project environment variables set `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` and redeploy. Python packages, together with the checkpoint, exceed the standard 500 MB uncompressed Python function bundle limit; the 5 GB Large Functions beta is necessary.
4. Test `/api/health` then upload a small MRI to the site. The default Vercel request body limit is **4.5 MB including multipart overhead**; the UI limits the image file to 4 MiB. The first prediction may have a noticeable cold start as the model loads.

**Deployment has been tested locally, not on a Vercel project.** If your Vercel project cannot enable Large Functions or the function exceeds its memory allowance, use the separate React + FastAPI package and host the Python API on a machine/container service with sufficient memory. A single Docker host can serve both too, but that is a different deployment path.

This is a school demonstration of a dataset classifier, not a clinical diagnostic system. Class scores are model outputs, and Grad-CAM is not a tumor boundary. Do not upload identifiable patient images to a public school demo.
