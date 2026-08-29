import os, time
os.environ.update({"__NV_PRIME_RENDER_OFFLOAD":"1","__GLX_VENDOR_LIBRARY_NAME":"nvidia",
                   "__EGL_VENDOR_LIBRARY_FILENAMES":"/usr/share/glvnd/egl_vendor.d/10_nvidia.json"})
from playwright.sync_api import sync_playwright
OUT="/tmp/site4k_frames"; os.makedirs(OUT, exist_ok=True)
N=600
with sync_playwright() as p:
    b=p.chromium.launch(args=['--use-gl=angle','--use-angle=gl','--enable-gpu','--ignore-gpu-blocklist','--disable-dev-shm-usage'])
    pg=b.new_page(viewport={'width':3840,'height':2160})
    pg.goto('http://127.0.0.1:8233/scene.html', wait_until='load', timeout=180000)
    pg.wait_for_function("window.__ready>=3", timeout=180000); pg.wait_for_timeout(4000)
    r=pg.evaluate("(()=>{const c=document.querySelector('canvas');const gl=c.getContext('webgl2');const d=gl.getExtension('WEBGL_debug_renderer_info');return gl.getParameter(d.UNMASKED_RENDERER_WEBGL);})()")
    print("renderer:", r, flush=True)
    assert "SwiftShader" not in r, "refusing to render on CPU"
    t0=time.time()
    for i in range(N):
        t=i/(N-1); e=t*t*(3-2*t)
        alt = 0.04 + 0.74*e                     # rise
        yaw = 196 + 158*e                       # and turn
        pg.evaluate(f"setShot({alt},{yaw})")
        pg.wait_for_timeout(28)
        pg.screenshot(path=f"{OUT}/f_{i:04d}.jpg", type="jpeg", quality=95)
        if i%100==0: print(f"  {i}/{N}  {(time.time()-t0)/max(i,1)*1000:.0f} ms/frame", flush=True)
    print(f"DONE {N} in {time.time()-t0:.0f}s", flush=True)
    b.close()
