/* Synchronized Dual-Canvas WebGL 3D Point Cloud & Camera Frustum Viewer for REMAP */
(function () {
  "use strict";

  function decodeBase64Bytes(b64) {
    if (!b64) return new Uint8Array(0);
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  function decodeSceneModel(modelRaw, gtPathB64, gtCount) {
    const qscale = modelRaw.points.qscale || 1.0;
    const pCount = modelRaw.points.count || 0;
    const xyzBytes = decodeBase64Bytes(modelRaw.points.xyz_b64);
    const q16 = new Int16Array(xyzBytes.buffer, xyzBytes.byteOffset, xyzBytes.byteLength / 2);
    const pos = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount * 3; i++) {
      pos[i] = (q16[i] / 32760.0) * qscale;
    }
    const rgbBytes = decodeBase64Bytes(modelRaw.points.rgb_b64);
    const col = new Float32Array(pCount * 3);
    for (let i = 0; i < pCount * 3; i++) {
      col[i] = rgbBytes[i] / 255.0;
    }

    // Build wireframe frustum line segments: 8 edges per camera pyramid (5 vertices: 0=apex, 1..4=corners)
    const fCount = modelRaw.cameras.frustum_count || 0;
    const fBytes = decodeBase64Bytes(modelRaw.cameras.frustums_b64);
    const fVerts = new Float32Array(fBytes.buffer, fBytes.byteOffset, fBytes.byteLength / 4);
    const flags = modelRaw.cameras.flags || [];
    const edges = [
      [0, 1], [0, 2], [0, 3], [0, 4],
      [1, 2], [2, 3], [3, 4], [4, 1],
    ];
    const linePos = new Float32Array(fCount * 8 * 2 * 3);
    const lineCol = new Float32Array(fCount * 8 * 2 * 3);
    let ptr = 0;
    for (let c = 0; c < fCount; c++) {
      const base = c * 15;
      const isBad = flags[c] === 1;
      const r = isBad ? 0.88 : 0.14;
      const g = isBad ? 0.18 : 0.36;
      const b = isBad ? 0.18 : 0.86;
      for (let e = 0; e < 8; e++) {
        const aIdx = base + edges[e][0] * 3;
        const bIdx = base + edges[e][1] * 3;
        linePos[ptr] = fVerts[aIdx];
        linePos[ptr + 1] = fVerts[aIdx + 1];
        linePos[ptr + 2] = fVerts[aIdx + 2];
        lineCol[ptr] = r;
        lineCol[ptr + 1] = g;
        lineCol[ptr + 2] = b;
        ptr += 3;

        linePos[ptr] = fVerts[bIdx];
        linePos[ptr + 1] = fVerts[bIdx + 1];
        linePos[ptr + 2] = fVerts[bIdx + 2];
        lineCol[ptr] = r;
        lineCol[ptr + 1] = g;
        lineCol[ptr + 2] = b;
        ptr += 3;
      }
    }

    let gtPos = new Float32Array(0);
    if (gtCount > 1 && gtPathB64) {
      const gBytes = decodeBase64Bytes(gtPathB64);
      const rawGt = new Float32Array(gBytes.buffer, gBytes.byteOffset, gBytes.byteLength / 4);
      // Convert polyline into dashed segment pairs so every WebGL implementation renders crisp segments
      const segs = [];
      for (let i = 0; i < gtCount - 1; i += 2) {
        const j = Math.min(i + 1, gtCount - 1);
        const dx = rawGt[j * 3] - rawGt[i * 3];
        const dy = rawGt[j * 3 + 1] - rawGt[i * 3 + 1];
        const dz = rawGt[j * 3 + 2] - rawGt[i * 3 + 2];
        if (dx * dx + dy * dy + dz * dz < 0.85) {
          segs.push(
            rawGt[i * 3], rawGt[i * 3 + 1], rawGt[i * 3 + 2],
            rawGt[j * 3], rawGt[j * 3 + 1], rawGt[j * 3 + 2]
          );
        }
      }
      gtPos = new Float32Array(segs);
    }

    return {
      pointCount: pCount,
      pointPos: pos,
      pointCol: col,
      frustumVertCount: fCount * 16,
      frustumPos: linePos,
      frustumCol: lineCol,
      gtVertCount: gtPos.length / 3,
      gtPos: gtPos,
      registeredCams: modelRaw.cameras.registered || 0,
    };
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1.0 / Math.tan(fovRad * 0.5);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4LookAt(eye, target, up) {
    let zx = eye[0] - target[0], zy = eye[1] - target[1], zz = eye[2] - target[2];
    let len = Math.hypot(zx, zy, zz) || 1;
    zx /= len; zy /= len; zz /= len;
    let xx = up[1] * zz - up[2] * zy;
    let xy = up[2] * zx - up[0] * zz;
    let xz = up[0] * zy - up[1] * zx;
    len = Math.hypot(xx, xy, xz) || 1;
    xx /= len; xy /= len; xz /= len;
    const yx = zy * xz - zz * xy;
    const yy = zz * xx - zx * xz;
    const yz = zx * xy - zy * xx;
    return new Float32Array([
      xx, yx, zx, 0,
      xy, yy, zy, 0,
      xz, yz, zz, 0,
      -(xx * eye[0] + xy * eye[1] + xz * eye[2]),
      -(yx * eye[0] + yy * eye[1] + yz * eye[2]),
      -(zx * eye[0] + zy * eye[1] + zz * eye[2]),
      1,
    ]);
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let r = 0; r < 4; r++) {
        out[c * 4 + r] =
          a[0 * 4 + r] * b[c * 4 + 0] +
          a[1 * 4 + r] * b[c * 4 + 1] +
          a[2 * 4 + r] * b[c * 4 + 2] +
          a[3 * 4 + r] * b[c * 4 + 3];
      }
    }
    return out;
  }

  function createProgram(gl, vsSrc, fsSrc) {
    const vs = gl.createShader(gl.VERTEX_SHADER);
    gl.shaderSource(vs, vsSrc);
    gl.compileShader(vs);
    const fs = gl.createShader(gl.FRAGMENT_SHADER);
    gl.shaderSource(fs, fsSrc);
    gl.compileShader(fs);
    const prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    return prog;
  }

  class ReconGLCanvas {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: true });
      this.gl = gl;
      if (!gl) return;

      const ptVS = `
        attribute vec3 aPos;
        attribute vec3 aCol;
        uniform mat4 uMVP;
        uniform float uPointSize;
        varying vec3 vCol;
        void main() {
          gl_Position = uMVP * vec4(aPos, 1.0);
          float dist = max(gl_Position.w, 0.6);
          gl_PointSize = clamp(uPointSize * (2.6 / dist), 1.4, 14.0);
          vCol = aCol;
        }
      `;
      const ptFS = `
        precision mediump float;
        varying vec3 vCol;
        void main() {
          vec2 p = gl_PointCoord * 2.0 - 1.0;
          float r2 = dot(p, p);
          if (r2 > 1.0) discard;
          float shade = 1.0 - 0.14 * r2;
          gl_FragColor = vec4(vCol * shade, 1.0);
        }
      `;

      const lnVS = `
        attribute vec3 aPos;
        attribute vec3 aCol;
        uniform mat4 uMVP;
        varying vec3 vCol;
        void main() {
          gl_Position = uMVP * vec4(aPos, 1.0);
          vCol = aCol;
        }
      `;
      const lnFS = `
        precision mediump float;
        varying vec3 vCol;
        uniform float uAlpha;
        void main() {
          gl_FragColor = vec4(vCol, uAlpha);
        }
      `;

      this.ptProg = createProgram(gl, ptVS, ptFS);
      this.lnProg = createProgram(gl, lnVS, lnFS);

      this.bufPtPos = gl.createBuffer();
      this.bufPtCol = gl.createBuffer();
      this.bufFrPos = gl.createBuffer();
      this.bufFrCol = gl.createBuffer();
      this.bufGtPos = gl.createBuffer();
      this.bufGtCol = gl.createBuffer();
      this.bufGridPos = gl.createBuffer();
      this.bufGridCol = gl.createBuffer();

      this.counts = { pts: 0, frustum: 0, gt: 0, grid: 0 };
      this._buildFloorGrid(-0.92);
    }

    _buildFloorGrid(yFloor) {
      const gl = this.gl;
      const verts = [];
      const cols = [];
      const N = 6;
      const span = 1.8;
      for (let i = -N; i <= N; i++) {
        const t = (i / N) * span;
        verts.push(-span, yFloor, t, span, yFloor, t);
        verts.push(t, yFloor, -span, t, yFloor, span);
        for (let k = 0; k < 4; k++) cols.push(0.54, 0.51, 0.46);
      }
      this.counts.grid = verts.length / 3;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufGridPos);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufGridCol);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cols), gl.STATIC_DRAW);
    }

    uploadModel(decoded) {
      const gl = this.gl;
      if (!gl) return;
      this.counts.pts = decoded.pointCount;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPtPos);
      gl.bufferData(gl.ARRAY_BUFFER, decoded.pointPos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPtCol);
      gl.bufferData(gl.ARRAY_BUFFER, decoded.pointCol, gl.STATIC_DRAW);

      this.counts.frustum = decoded.frustumVertCount;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufFrPos);
      gl.bufferData(gl.ARRAY_BUFFER, decoded.frustumPos, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.bufFrCol);
      gl.bufferData(gl.ARRAY_BUFFER, decoded.frustumCol, gl.STATIC_DRAW);

      this.counts.gt = decoded.gtVertCount;
      if (decoded.gtVertCount > 0) {
        const gtCols = new Float32Array(decoded.gtVertCount * 3);
        for (let i = 0; i < decoded.gtVertCount; i++) {
          gtCols[i * 3] = 0.04;
          gtCols[i * 3 + 1] = 0.62;
          gtCols[i * 3 + 2] = 0.42;
        }
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufGtPos);
        gl.bufferData(gl.ARRAY_BUFFER, decoded.gtPos, gl.STATIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufGtCol);
        gl.bufferData(gl.ARRAY_BUFFER, gtCols, gl.STATIC_DRAW);
      }
    }

    render(camState, opts) {
      const gl = this.gl;
      if (!gl) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const h = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w;
        this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      if (opts.darkBg) {
        gl.clearColor(0.078, 0.086, 0.106, 1.0);
      } else {
        gl.clearColor(0.965, 0.957, 0.933, 1.0);
      }
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.enable(gl.DEPTH_TEST);

      const cp = Math.cos(camState.pitch);
      const eye = [
        camState.target[0] + camState.dist * cp * Math.sin(camState.yaw),
        camState.target[1] + camState.dist * Math.sin(camState.pitch),
        camState.target[2] + camState.dist * cp * Math.cos(camState.yaw),
      ];
      const proj = mat4Perspective((43 * Math.PI) / 180, w / h, 0.05, 30.0);
      const view = mat4LookAt(eye, camState.target, [0, 1, 0]);
      const mvp = mat4Mul(proj, view);

      // Subtle reference floor grid
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
      this._drawLines(mvp, this.bufGridPos, this.bufGridCol, this.counts.grid, opts.darkBg ? 0.14 : 0.18);

      // True-RGB 3D Point Cloud
      if (this.counts.pts > 0) {
        gl.disable(gl.BLEND);
        gl.useProgram(this.ptProg);
        gl.uniformMatrix4fv(gl.getUniformLocation(this.ptProg, "uMVP"), false, mvp);
        gl.uniform1f(gl.getUniformLocation(this.ptProg, "uPointSize"), opts.pointSize * dpr);

        const aPos = gl.getAttribLocation(this.ptProg, "aPos");
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPtPos);
        gl.enableVertexAttribArray(aPos);
        gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

        const aCol = gl.getAttribLocation(this.ptProg, "aCol");
        gl.bindBuffer(gl.ARRAY_BUFFER, this.bufPtCol);
        gl.enableVertexAttribArray(aCol);
        gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);

        gl.drawArrays(gl.POINTS, 0, this.counts.pts);
      }

      gl.enable(gl.BLEND);
      // Ground-truth loop
      if (opts.showGT && this.counts.gt > 0) {
        this._drawLines(mvp, this.bufGtPos, this.bufGtCol, this.counts.gt, 0.90);
      }
      // 3D Camera Frustum Pyramids
      if (opts.showFrustums && this.counts.frustum > 0) {
        this._drawLines(mvp, this.bufFrPos, this.bufFrCol, this.counts.frustum, 0.88);
      }
    }

    _drawLines(mvp, posBuf, colBuf, vertCount, alpha) {
      if (vertCount <= 0) return;
      const gl = this.gl;
      gl.useProgram(this.lnProg);
      gl.uniformMatrix4fv(gl.getUniformLocation(this.lnProg, "uMVP"), false, mvp);
      gl.uniform1f(gl.getUniformLocation(this.lnProg, "uAlpha"), alpha);

      const aPos = gl.getAttribLocation(this.lnProg, "aPos");
      gl.bindBuffer(gl.ARRAY_BUFFER, posBuf);
      gl.enableVertexAttribArray(aPos);
      gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

      const aCol = gl.getAttribLocation(this.lnProg, "aCol");
      gl.bindBuffer(gl.ARRAY_BUFFER, colBuf);
      gl.enableVertexAttribArray(aCol);
      gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);

      gl.drawArrays(gl.LINES, 0, vertCount);
    }
  }

  function initStudio() {
    const scenes = window.REMAP_3D_SCENES || [];
    if (!scenes.length) return;

    const cLeft = document.getElementById("gl-canvas-glomap");
    const cRight = document.getElementById("gl-canvas-remap");
    if (!cLeft || !cRight) return;

    const viewLeft = new ReconGLCanvas(cLeft);
    const viewRight = new ReconGLCanvas(cRight);

    const decodedCache = {};
    const camState = { yaw: 0.65, pitch: 0.42, dist: 3.25, target: [0, 0.08, 0] };
    const opts = {
      autoRotate: true,
      showFrustums: true,
      showGT: true,
      darkBg: false,
      pointSize: 3.4,
    };
    let activeScene = scenes[0];

    function selectScene(sceneId) {
      const sc = scenes.find((s) => s.id === sceneId) || scenes[0];
      activeScene = sc;
      if (!decodedCache[sc.id]) {
        decodedCache[sc.id] = {
          glo: decodeSceneModel(sc.glomap, sc.gt_path_b64, sc.gt_path_count),
          rem: decodeSceneModel(sc.remap, sc.gt_path_b64, sc.gt_path_count),
        };
      }
      const pair = decodedCache[sc.id];
      viewLeft.uploadModel(pair.glo);
      viewRight.uploadModel(pair.rem);

      camState.yaw = sc.default_view.yaw;
      camState.pitch = sc.default_view.pitch;
      camState.dist = sc.default_view.dist;
      camState.target = sc.default_view.target.slice();

      // Update UI badges & text
      document.querySelectorAll(".scene-tab").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.scene === sc.id);
      });
      document.getElementById("scene-dataset-label").textContent = sc.dataset;
      document.getElementById("scene-challenge-text").textContent = sc.challenge;
      document.getElementById("scene-vlm-calls").textContent = sc.vlm_calls;
      document.getElementById("glo-auc-badge").textContent = sc.glo_metric;
      document.getElementById("glo-note-chip").textContent =
        `${sc.glo_note} · ${pair.glo.pointCount.toLocaleString()} pts`;
      document.getElementById("rem-auc-badge").textContent = sc.ours_metric;
      document.getElementById("rem-note-chip").textContent =
        `${sc.ours_note} · ${pair.rem.pointCount.toLocaleString()} pts`;
    }

    // Synchronized pointer orbit + pan + wheel zoom on BOTH canvases
    function attachOrbit(canvas) {
      let dragging = false;
      let panMode = false;
      let lastX = 0;
      let lastY = 0;

      canvas.addEventListener("pointerdown", (e) => {
        dragging = true;
        panMode = e.button === 2 || e.shiftKey;
        lastX = e.clientX;
        lastY = e.clientY;
        opts.autoRotate = false;
        const btnAuto = document.getElementById("toggle-autorotate");
        if (btnAuto) btnAuto.classList.remove("active");
        canvas.setPointerCapture(e.pointerId);
      });

      canvas.addEventListener("pointermove", (e) => {
        if (!dragging) return;
        const dx = e.clientX - lastX;
        const dy = e.clientY - lastY;
        lastX = e.clientX;
        lastY = e.clientY;
        if (panMode) {
          const scale = camState.dist * 0.0016;
          const cy = Math.cos(camState.yaw);
          const sy = Math.sin(camState.yaw);
          camState.target[0] -= dx * cy * scale;
          camState.target[2] += dx * sy * scale;
          camState.target[1] += dy * scale;
        } else {
          camState.yaw -= dx * 0.0075;
          camState.pitch = Math.max(-1.25, Math.min(1.42, camState.pitch + dy * 0.0065));
        }
      });

      const endDrag = () => { dragging = false; };
      canvas.addEventListener("pointerup", endDrag);
      canvas.addEventListener("pointercancel", endDrag);
      canvas.addEventListener("contextmenu", (e) => e.preventDefault());

      canvas.addEventListener("wheel", (e) => {
        e.preventDefault();
        const factor = Math.exp(e.deltaY * 0.0011);
        camState.dist = Math.max(0.85, Math.min(8.5, camState.dist * factor));
      }, { passive: false });
    }

    attachOrbit(cLeft);
    attachOrbit(cRight);

    // Bind toolbar buttons
    document.querySelectorAll(".scene-tab").forEach((btn) => {
      btn.addEventListener("click", () => selectScene(btn.dataset.scene));
    });

    const bindToggle = (id, key, onChange) => {
      const el = document.getElementById(id);
      if (!el) return;
      el.addEventListener("click", () => {
        opts[key] = !opts[key];
        el.classList.toggle("active", opts[key]);
        if (onChange) onChange(opts[key]);
      });
    };

    bindToggle("toggle-autorotate", "autoRotate");
    bindToggle("toggle-frustums", "showFrustums");
    bindToggle("toggle-gt", "showGT");
    bindToggle("toggle-darkbg", "darkBg", (isDark) => {
      document.querySelectorAll(".canvas-panel").forEach((p) => p.classList.toggle("dark-canvas", isDark));
    });

    const resetBtn = document.getElementById("btn-reset-view");
    if (resetBtn) {
      resetBtn.addEventListener("click", () => {
        camState.yaw = activeScene.default_view.yaw;
        camState.pitch = activeScene.default_view.pitch;
        camState.dist = activeScene.default_view.dist;
        camState.target = activeScene.default_view.target.slice();
      });
    }

    const ptSlider = document.getElementById("slider-ptsize");
    if (ptSlider) {
      ptSlider.addEventListener("input", () => {
        opts.pointSize = parseFloat(ptSlider.value);
      });
    }

    selectScene("temple");

    let lastTs = performance.now();
    function tick(now) {
      const dt = Math.min((now - lastTs) / 1000, 0.05);
      lastTs = now;
      if (opts.autoRotate) {
        camState.yaw += dt * 0.28;
      }
      viewLeft.render(camState, opts);
      viewRight.render(camState, opts);
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  }

  document.addEventListener("DOMContentLoaded", initStudio);
})();
