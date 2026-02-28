/* ============================================================
   Kernel SVM — Data & Configuration
   Generates 2-class nonlinearly separable 2D data (circular
   pattern) with an RBF kernel classify function and support
   vector indices.
   ============================================================ */
(function () {
    'use strict';

    /* ---------- Seeded PRNG (LCG, seed=73) ---------- */
    var seed = 73;
    function rand() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }
    function randn() {
        var u = rand(), v = rand();
        return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }

    /* ---------- Generate 60 points, 2 classes (circular pattern) ----------
       Class 0: inner ring (radius ~ 2)
       Class 1: outer ring (radius ~ 4.5)
       Both centered at (5, 5)
    */
    var points = [];
    var cx = 5, cy = 5;
    var i, angle, r, px, py;

    /* Class 0 — inner cluster (radius ~ 2) */
    for (i = 0; i < 30; i++) {
        angle = rand() * 2 * Math.PI;
        r = 1.8 + randn() * 0.5;
        r = Math.max(0.3, r);
        px = cx + r * Math.cos(angle);
        py = cy + r * Math.sin(angle);
        points.push({
            x: Math.round(Math.max(0.2, Math.min(9.8, px)) * 100) / 100,
            y: Math.round(Math.max(0.2, Math.min(9.8, py)) * 100) / 100,
            cls: 0
        });
    }

    /* Class 1 — outer ring (radius ~ 4.2) */
    for (i = 0; i < 30; i++) {
        angle = rand() * 2 * Math.PI;
        r = 4.2 + randn() * 0.6;
        r = Math.max(2.8, r);
        px = cx + r * Math.cos(angle);
        py = cy + r * Math.sin(angle);
        points.push({
            x: Math.round(Math.max(0.2, Math.min(9.8, px)) * 100) / 100,
            y: Math.round(Math.max(0.2, Math.min(9.8, py)) * 100) / 100,
            cls: 1
        });
    }

    /* ---------- RBF Kernel classify function ----------
       Decision boundary is roughly a circle of radius ~3.1 around (5,5).
       The gamma parameter controls how tight the boundary curves.
       Larger gamma = tighter boundary; smaller gamma = smoother boundary.
    */

    function makeClassifyFn(C, gamma) {
        /* Simulate RBF SVM behavior:
           Points closer to center => class 0, farther => class 1
           gamma affects the sharpness of the boundary transition
           C affects the tolerance for misclassification (shifts the effective radius)
        */
        var baseRadius = 3.1;
        /* C effect: higher C = boundary fits data tighter */
        var cEffect = 0.15 * Math.log10(C + 0.01);
        /* gamma effect: higher gamma = more curved (smaller effective radius for tight fit) */
        var effectiveRadius = baseRadius + cEffect;
        var sharpness = gamma * 1.5;

        return function (px, py) {
            var dx = px - cx;
            var dy = py - cy;
            var dist = Math.sqrt(dx * dx + dy * dy);
            /* Use a sigmoid-like transition controlled by gamma */
            var score = 1 / (1 + Math.exp(-sharpness * (dist - effectiveRadius)));
            return score < 0.5 ? 0 : 1;
        };
    }

    /* Default classify: C=1, gamma=1 */
    var defaultClassifyFn = makeClassifyFn(1.0, 1.0);

    function classifyFn(px, py) {
        return defaultClassifyFn(px, py);
    }

    /* ---------- Support vector indices ----------
       SVs are points near the decision boundary (within a band around radius ~3.1)
    */

    function getSupportVectorIndices(C, gamma) {
        var baseRadius = 3.1;
        var cEffect = 0.15 * Math.log10(C + 0.01);
        var effectiveRadius = baseRadius + cEffect;
        /* Band width inversely proportional to gamma */
        var bandWidth = 1.2 / Math.sqrt(gamma);
        var svIndices = [];

        points.forEach(function (p, idx) {
            var dx = p.x - cx;
            var dy = p.y - cy;
            var dist = Math.sqrt(dx * dx + dy * dy);
            if (Math.abs(dist - effectiveRadius) < bandWidth) {
                svIndices.push(idx);
            }
        });

        /* Ensure at least 4 SVs */
        if (svIndices.length < 4) {
            var allDists = points.map(function (p, idx) {
                var dx = p.x - cx;
                var dy = p.y - cy;
                return { idx: idx, dist: Math.abs(Math.sqrt(dx * dx + dy * dy) - effectiveRadius) };
            });
            allDists.sort(function (a, b) { return a.dist - b.dist; });
            svIndices = allDists.slice(0, Math.max(4, svIndices.length)).map(function (d) { return d.idx; });
        }

        return svIndices;
    }

    var defaultSVIndices = getSupportVectorIndices(1.0, 1.0);

    /* ---------- Export ---------- */

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.modelData = {
        config: {
            width: 800,
            height: 400,
            xDomain: [0, 10],
            yDomain: [0, 10],
            accentColor: '#f0883e',
            xLabel: 'Feature x\u2081',
            yLabel: 'Feature x\u2082'
        },
        points: points,
        classifyFn: classifyFn,
        makeClassifyFn: makeClassifyFn,
        getSupportVectorIndices: getSupportVectorIndices,
        supportVectorIndices: defaultSVIndices
    };
})();
