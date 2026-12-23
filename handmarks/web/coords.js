// The only place where screen, crop and frame positions are converted. Used by app.js and by tests/coords.test.js.
//
// frame: original 1920x1080 picture, pixel INDEX: a whole number is the centre of a pixel (as the cameras, and foottest/grid.py).
// crop:  the cut picture, pixel EDGES: 0 is the left edge of its first pixel, whose centre is 0.5. This is what a canvas draws in.
// So frame = crop corner + crop position - 0.5.
// view:  {z, ox, oy}: z screen pixels per picture pixel; (ox, oy) = where the crop's corner is on the canvas.
(function (root) {
  const cropToFrame = (crop, p) => [crop[0] + p[0] - 0.5, crop[1] + p[1] - 0.5];
  const frameToCrop = (crop, p) => [p[0] - crop[0] + 0.5, p[1] - crop[1] + 0.5];
  const screenToCrop = (v, p) => [(p[0] - v.ox) / v.z, (p[1] - v.oy) / v.z];
  const cropToScreen = (v, p) => [p[0] * v.z + v.ox, p[1] * v.z + v.oy];
  const screenToFrame = (crop, v, p) => cropToFrame(crop, screenToCrop(v, p));
  const frameToScreen = (crop, v, p) => cropToScreen(v, frameToCrop(crop, p));
  // Zoom by `by`, keeping the picture point under screen point p where it is.
  function zoomAt(v, p, by, min, max) {
    const z = Math.min(max, Math.max(min, v.z * by)), c = screenToCrop(v, p);
    return { z, ox: p[0] - c[0] * z, oy: p[1] - c[1] * z };
  }
  // View that shows a frame-edge box [x0,y0,x1,y1] in the middle of a w x h canvas, with a margin.
  function fit(crop, box, w, h, margin) {
    const z = Math.min(w / ((box[2] - box[0]) * margin), h / ((box[3] - box[1]) * margin));
    return { z, ox: w / 2 - ((box[0] + box[2]) / 2 - crop[0]) * z, oy: h / 2 - ((box[1] + box[3]) / 2 - crop[1]) * z };
  }
  const api = { cropToFrame, frameToCrop, screenToCrop, cropToScreen, screenToFrame, frameToScreen, zoomAt, fit };
  if (typeof module !== "undefined") module.exports = api; else root.Coords = api;
})(this);
