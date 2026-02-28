/* ============================================================
   Linear SVM — Data & Configuration
   Generates 2-class nearly-separable 2D data with a linear
   decision boundary, margin band, and support vector indices.
   ============================================================ */
(function () {
    'use strict';

    /* ---------- Seeded PRNG (LCG, seed=42) ---------- */
    var seed = 42;
    function rand() {
        seed = (seed * 16807 + 0) % 2147483647;
        return (seed - 1) / 2147483646;
    }
    function randn() {
        var u = rand(), v = rand();
        return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
    }

    /* ---------- Generate 50 points, 2 classes ---------- */
    var points = [];
    var i, x, y;

    /* Class 0 — cluster around (3, 6.5) */
    for (i = 0; i < 25; i++) {
        x = 3 + randn() * 1.3;
        y = 6.5 + randn() * 1.3;
        points.push({
            x: Math.round(Math.max(0.2, Math.min(9.8, x)) * 100) / 100,
            y: Math.round(Math.max(0.2, Math.min(9.8, y)) * 100) / 100,
            cls: 0
        });
    }

    /* Class 1 — cluster around (7, 3.5) */
    for (i = 0; i < 25; i++) {
        x = 7 + randn() * 1.3;
        y = 3.5 + randn() * 1.3;
        points.push({
            x: Math.round(Math.max(0.2, Math.min(9.8, x)) * 100) / 100,
            y: Math.round(Math.max(0.2, Math.min(9.8, y)) * 100) / 100,
            cls: 1
        });
    }

    /* ---------- Linear decision boundary: w . x + b = 0 ----------
       w = [0.6, 0.6],  b = -5.4
       Boundary line: 0.6*x1 + 0.6*x2 - 5.4 = 0  =>  x2 = 9 - x1
       Margin width = 2 / ||w|| = 2 / sqrt(0.72) ~ 2.357
       Margin offset per side along normal ~ 1.178
       Margin lines: 0.6*x1 + 0.6*x2 - 5.4 = +/- 1
       Upper: x2 = 9 - x1 + 1/0.6 = 10.667 - x1
       Lower: x2 = 9 - x1 - 1/0.6 = 7.333 - x1
    */

    var wNorm = Math.sqrt(0.6 * 0.6 + 0.6 * 0.6); /* ~0.8485 */

    /* Decision boundary parameters for different C values */
    /* As C decreases, margin widens; as C increases, margin narrows */
    function getModelParams(C) {
        /* Simulate effect of C on margin width */
        /* Larger C = narrower margin (hard), smaller C = wider margin (soft) */
        var baseMarginOffset = 1.0 / 0.6; /* ~1.667 in feature space per side */
        var cFactor = 1.0 / (1.0 + 0.5 * Math.log(C + 0.01) + 1.5);
        /* Clamp factor between 0.4 and 2.5 */
        cFactor = Math.max(0.4, Math.min(2.5, 0.6 + 1.8 * (1.0 / (1.0 + C * 0.1))));
        var marginOffset = baseMarginOffset * cFactor;

        return {
            w: [0.6, 0.6],
            b: -5.4,
            marginOffset: marginOffset
        };
    }

    /* Default C = 1 */
    var defaultParams = getModelParams(1.0);

    /* ---------- Boundary and margin line points ---------- */

    function getBoundaryLine() {
        /* x2 = 9 - x1 */
        return [
            { x: 0, y: 9 },
            { x: 9, y: 0 }
        ];
    }

    function getMarginLines(C) {
        var params = getModelParams(C);
        var offset = params.marginOffset;
        /* Upper margin: x2 = (9 + offset) - x1 */
        /* Lower margin: x2 = (9 - offset) - x1 */
        return {
            plus: [
                { x: 0, y: 9 + offset },
                { x: 9 + offset, y: 0 }
            ],
            minus: [
                { x: 0, y: 9 - offset },
                { x: 9 - offset, y: 0 }
            ]
        };
    }

    /* ---------- Classify function ---------- */

    function classifyFn(px, py) {
        /* w . x + b = 0.6*px + 0.6*py - 5.4 */
        var val = 0.6 * px + 0.6 * py - 5.4;
        return val >= 0 ? 0 : 1;
    }

    /* ---------- Support vector indices ----------
       SVs are points closest to the decision boundary (within margin band) */

    function getSupportVectorIndices(C) {
        var params = getModelParams(C);
        var threshold = params.marginOffset * wNorm * 1.05; /* slightly generous */
        var svIndices = [];

        points.forEach(function (p, idx) {
            var dist = Math.abs(0.6 * p.x + 0.6 * p.y - 5.4) / wNorm;
            if (dist <= threshold) {
                svIndices.push(idx);
            }
        });

        /* Ensure at least 3 SVs by taking the closest points */
        if (svIndices.length < 3) {
            var allDists = points.map(function (p, idx) {
                return { idx: idx, dist: Math.abs(0.6 * p.x + 0.6 * p.y - 5.4) / wNorm };
            });
            allDists.sort(function (a, b) { return a.dist - b.dist; });
            svIndices = allDists.slice(0, Math.max(3, svIndices.length)).map(function (d) { return d.idx; });
        }

        return svIndices;
    }

    var defaultSVIndices = getSupportVectorIndices(1.0);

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
        getBoundaryLine: getBoundaryLine,
        getMarginLines: getMarginLines,
        getModelParams: getModelParams,
        getSupportVectorIndices: getSupportVectorIndices,
        supportVectorIndices: defaultSVIndices,
        boundaryLine: getBoundaryLine(),
        marginLines: getMarginLines(1.0)
    };
})();
