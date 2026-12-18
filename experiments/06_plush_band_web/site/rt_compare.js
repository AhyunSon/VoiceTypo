// dev helper: render the 3D stage at 2000×1030 and compare patch colours / side-by-side with the Cycles pose frame
// usage in the console of perform3d.html:  await (await import('./rt_compare.js')).compare(0, 180)
export async function compare(yaw = 0, A = 180, patches = PATCHES) {
  const rt = window.__rt, P = window.__perf.P, r = rt.renderer, gl = r.getContext();
  window.__rtPose = { yaw, A, bounce: 0, trem: 0 };
  await new Promise(res => setTimeout(res, 2500));                 // let the yarn settle
  const W = 2000, H = 1030, oldPR = r.getPixelRatio(), old = r.getSize(new (await import('three')).Vector2());
  r.setPixelRatio(1); r.setSize(W, H, false);
  r.clear(); r.render(rt.bg, rt.bgCam); r.clearDepth(); rt.dolls.forEach((d, i) => r.render(rt.scenes[i], rt.cam));
  const px = new Uint8Array(W * H * 4); gl.readPixels(0, 0, W, H, gl.RGBA, gl.UNSIGNED_BYTE, px);
  r.setPixelRatio(oldPR); r.setSize(old.x, old.y, false);
  // 3D image (flip rows) composited over the plate
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H * 2; const c = cv.getContext('2d');
  const plate = await img('assets3d/plate_hi.jpg'); c.drawImage(plate, 0, 0, W, H); c.drawImage(plate, 0, H, W, H);
  const id = new ImageData(W, H); for (let y = 0; y < H; y++) id.data.set(px.subarray((H - 1 - y) * W * 4, (H - y) * W * 4), y * W * 4);
  const t = document.createElement('canvas'); t.width = W; t.height = H; t.getContext('2d').putImageData(id, 0, 0); c.drawImage(t, 0, 0);
  const key = String(((yaw % 360) + 360) % 360).padStart(3, '0') + '_' + String(A).padStart(3, '0');
  for (const d of ['yellow', 'pink']) { const g = await (await fetch(`grid/${d}/grid.json`)).json(); c.drawImage(await img(`grid/${d}/${key}.webp`), g.x, H + g.y, g.w, g.h); }
  const out = {};
  for (const [name, [x, y, rr]] of Object.entries(patches)) {
    const m = (yy) => { const d = c.getImageData(x - rr, yy - rr, rr * 2, rr * 2).data; let s = [0, 0, 0]; for (let i = 0; i < d.length; i += 4) { s[0] += d[i]; s[1] += d[i + 1]; s[2] += d[i + 2]; } return s.map(v => Math.round(v / (d.length / 4))); };
    out[name] = { rt: m(y), cycles: m(H + y) };
    c.strokeStyle = '#0f0'; c.strokeRect(x - rr, y - rr, rr * 2, rr * 2); c.strokeRect(x - rr, H + y - rr, rr * 2, rr * 2);
  }
  window.__cmpURL = cv.toDataURL('image/jpeg', .85);
  return out;
}
const PATCHES = { y_chest: [259, 600, 22], y_hair: [262, 232, 14], y_belly: [250, 760, 22], p_chest: [1020, 600, 22], p_hair: [880, 190, 14], p_head: [1035, 400, 16] };
function img(src) { return new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; }); }
