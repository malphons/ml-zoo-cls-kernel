/* ============================================================
   ML Zoo — Shared 2D Classification Diagram for SVM / Kernel Models
   Shows a 2D feature space with decision boundaries, margin bands,
   colored decision regions, and highlighted support vectors.
   ============================================================ */
(function () {
    'use strict';

    var svg, g, width, height, xScale, yScale, zoom;
    var config = {};
    var margin = { top: 20, right: 30, bottom: 45, left: 55 };

    var CLASS_COLORS = ['#58a6ff', '#f85149', '#3fb950', '#d29922'];

    function init(containerSelector, cfg) {
        config = cfg || {};
        var container = document.querySelector(containerSelector);
        if (!container) return;

        width  = config.width  || container.clientWidth || 800;
        height = config.height || 400;

        svg = d3.select(containerSelector)
            .append('svg')
            .attr('viewBox', '0 0 ' + width + ' ' + height)
            .attr('preserveAspectRatio', 'xMidYMid meet')
            .style('width', '100%')
            .style('max-height', height + 'px');

        /* Clip path */
        svg.append('defs')
            .append('clipPath')
            .attr('id', 'plot-clip')
            .append('rect')
            .attr('x', margin.left)
            .attr('y', margin.top)
            .attr('width', width - margin.left - margin.right)
            .attr('height', height - margin.top - margin.bottom);

        g = svg.append('g').attr('clip-path', 'url(#plot-clip)');

        /* Scales */
        var xDomain = config.xDomain || [0, 10];
        var yDomain = config.yDomain || [0, 10];

        xScale = d3.scaleLinear().domain(xDomain).range([margin.left, width - margin.right]);
        yScale = d3.scaleLinear().domain(yDomain).range([height - margin.bottom, margin.top]);

        /* Grid */
        var xGrid = svg.append('g')
            .attr('transform', 'translate(0,' + (height - margin.bottom) + ')')
            .call(d3.axisBottom(xScale).ticks(8).tickSize(-(height - margin.top - margin.bottom)).tickFormat(''));
        xGrid.attr('opacity', 0.08).select('.domain').remove();

        var yGrid = svg.append('g')
            .attr('transform', 'translate(' + margin.left + ',0)')
            .call(d3.axisLeft(yScale).ticks(6).tickSize(-(width - margin.left - margin.right)).tickFormat(''));
        yGrid.attr('opacity', 0.08).select('.domain').remove();

        var axisColor = getComputedStyle(document.documentElement).getPropertyValue('--text-muted') || '#6e7681';

        /* Axes */
        svg.append('g')
            .attr('class', 'x-axis')
            .attr('transform', 'translate(0,' + (height - margin.bottom) + ')')
            .call(d3.axisBottom(xScale).ticks(8))
            .selectAll('text,line,path').attr('stroke', axisColor).attr('fill', axisColor);

        svg.append('g')
            .attr('class', 'y-axis')
            .attr('transform', 'translate(' + margin.left + ',0)')
            .call(d3.axisLeft(yScale).ticks(6))
            .selectAll('text,line,path').attr('stroke', axisColor).attr('fill', axisColor);

        if (config.xLabel) {
            svg.append('text').attr('x', width / 2).attr('y', height - 5)
                .attr('text-anchor', 'middle').attr('fill', axisColor).attr('font-size', '12px')
                .text(config.xLabel);
        }
        if (config.yLabel) {
            svg.append('text').attr('x', -height / 2).attr('y', 15)
                .attr('transform', 'rotate(-90)').attr('text-anchor', 'middle')
                .attr('fill', axisColor).attr('font-size', '12px').text(config.yLabel);
        }

        /* Zoom */
        zoom = d3.zoom().scaleExtent([0.5, 5])
            .on('zoom', function (event) { g.attr('transform', event.transform); });
        svg.call(zoom);
    }

    /* ---------- Draw classification points ---------- */

    function drawPoints(points, opts) {
        opts = opts || {};
        var radius = opts.radius || 5;
        var svIndices = opts.supportVectorIndices || [];

        g.selectAll('.data-point').remove();

        var pts = g.selectAll('.data-point')
            .data(points)
            .enter()
            .append('circle')
            .attr('class', 'data-point')
            .attr('cx', function (d) { return xScale(d.x); })
            .attr('cy', function (d) { return yScale(d.y); })
            .attr('r', 0)
            .attr('fill', function (d) { return CLASS_COLORS[d.cls || 0]; })
            .attr('opacity', 0.8)
            .attr('stroke', '#fff')
            .attr('stroke-width', 1);

        pts.transition().duration(400).delay(function (d, i) { return i * 15; })
            .attr('r', function (d, i) {
                return svIndices.indexOf(i) !== -1 ? radius + 3 : radius;
            })
            .attr('stroke-width', function (d, i) {
                return svIndices.indexOf(i) !== -1 ? 2.5 : 1;
            })
            .attr('stroke', function (d, i) {
                return svIndices.indexOf(i) !== -1 ? '#e3b341' : '#fff';
            });

        pts.on('mouseover', function (event, d) {
                d3.select(this).attr('opacity', 1).attr('r', radius + 3);
                showTooltip(event, d);
            })
            .on('mouseout', function (event, d) {
                var idx = points.indexOf(d);
                var isSV = svIndices.indexOf(idx) !== -1;
                d3.select(this)
                    .attr('opacity', 0.8)
                    .attr('r', isSV ? radius + 3 : radius);
                hideTooltip();
            });
    }

    /* ---------- Draw decision regions (heatmap) ---------- */

    function drawRegions(classifyFn, opts) {
        opts = opts || {};
        g.selectAll('.region-cell').remove();

        var xd = config.xDomain || [0, 10];
        var yd = config.yDomain || [0, 10];
        var res = opts.resolution || 50;
        var dx = (xd[1] - xd[0]) / res;
        var dy = (yd[1] - yd[0]) / res;
        var cellW = (width - margin.left - margin.right) / res;
        var cellH = (height - margin.top - margin.bottom) / res;

        var cells = [];
        for (var i = 0; i < res; i++) {
            for (var j = 0; j < res; j++) {
                var cx = xd[0] + (i + 0.5) * dx;
                var cy = yd[0] + (j + 0.5) * dy;
                cells.push({ x: cx, y: cy, cls: classifyFn(cx, cy), i: i, j: j });
            }
        }

        g.selectAll('.region-cell')
            .data(cells)
            .enter()
            .append('rect')
            .attr('class', 'region-cell')
            .attr('x', function (d) { return margin.left + d.i * cellW; })
            .attr('y', function (d) { return margin.top + (res - 1 - d.j) * cellH; })
            .attr('width', cellW + 0.5)
            .attr('height', cellH + 0.5)
            .attr('fill', function (d) { return CLASS_COLORS[d.cls || 0]; })
            .attr('opacity', 0)
            .transition()
            .duration(300)
            .attr('opacity', opts.opacity || 0.12);
    }

    /* ---------- Draw decision boundary ---------- */

    function drawDecisionBoundary(boundaryPoints, opts) {
        opts = opts || {};
        g.selectAll('.decision-boundary').remove();

        if (!boundaryPoints || boundaryPoints.length < 2) return;

        var lineGen = d3.line()
            .x(function (d) { return xScale(d.x); })
            .y(function (d) { return yScale(d.y); })
            .curve(opts.curve || d3.curveBasis);

        g.append('path')
            .attr('class', 'decision-boundary')
            .attr('d', lineGen(boundaryPoints))
            .attr('fill', 'none')
            .attr('stroke', opts.color || '#e3b341')
            .attr('stroke-width', opts.width || 2.5)
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', opts.opacity || 0.9);
    }

    /* ---------- Draw margin band (dashed lines) ---------- */

    function drawMargin(marginPlusPoints, marginMinusPoints, opts) {
        opts = opts || {};
        g.selectAll('.margin-line').remove();

        if (!marginPlusPoints || !marginMinusPoints) return;

        var lineGen = d3.line()
            .x(function (d) { return xScale(d.x); })
            .y(function (d) { return yScale(d.y); })
            .curve(opts.curve || d3.curveLinear);

        /* Positive margin line */
        g.append('path')
            .attr('class', 'margin-line')
            .attr('d', lineGen(marginPlusPoints))
            .attr('fill', 'none')
            .attr('stroke', opts.color || '#8b949e')
            .attr('stroke-width', opts.width || 1.5)
            .attr('stroke-dasharray', '6 4')
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', opts.opacity || 0.6);

        /* Negative margin line */
        g.append('path')
            .attr('class', 'margin-line')
            .attr('d', lineGen(marginMinusPoints))
            .attr('fill', 'none')
            .attr('stroke', opts.color || '#8b949e')
            .attr('stroke-width', opts.width || 1.5)
            .attr('stroke-dasharray', '6 4')
            .attr('opacity', 0)
            .transition()
            .duration(500)
            .attr('opacity', opts.opacity || 0.6);
    }

    /* ---------- Draw / highlight support vectors ---------- */

    function drawSupportVectors(points, svIndices, opts) {
        opts = opts || {};
        g.selectAll('.sv-ring').remove();

        if (!svIndices || svIndices.length === 0) return;

        var radius = opts.radius || 8;

        svIndices.forEach(function (idx) {
            if (idx < 0 || idx >= points.length) return;
            var d = points[idx];

            g.append('circle')
                .attr('class', 'sv-ring')
                .attr('cx', xScale(d.x))
                .attr('cy', yScale(d.y))
                .attr('r', 0)
                .attr('fill', 'none')
                .attr('stroke', '#e3b341')
                .attr('stroke-width', 2.5)
                .attr('opacity', 0.9)
                .transition()
                .duration(400)
                .attr('r', radius);
        });
    }

    /* ---------- Tooltip ---------- */

    var tooltipEl = null;

    function showTooltip(event, d) {
        if (!tooltipEl) {
            tooltipEl = document.createElement('div');
            tooltipEl.style.cssText = 'position:fixed;padding:6px 10px;background:rgba(0,0,0,.85);' +
                'color:#fff;font-size:12px;border-radius:4px;pointer-events:none;z-index:999;';
            document.body.appendChild(tooltipEl);
        }
        var label = d.label || ('Class ' + (d.cls || 0));
        tooltipEl.textContent = '(' + d.x.toFixed(2) + ', ' + d.y.toFixed(2) + ') — ' + label;
        tooltipEl.style.left = event.clientX + 12 + 'px';
        tooltipEl.style.top = event.clientY - 28 + 'px';
        tooltipEl.style.display = 'block';
    }

    function hideTooltip() {
        if (tooltipEl) tooltipEl.style.display = 'none';
    }

    /* ---------- Clear & reset ---------- */

    function clear() {
        if (g) g.selectAll('.data-point,.region-cell,.decision-boundary,.margin-line,.sv-ring').remove();
    }

    function resetZoom() {
        if (svg && zoom) svg.transition().duration(500).call(zoom.transform, d3.zoomIdentity);
    }

    /* ---------- Public API ---------- */

    window.MLZoo = window.MLZoo || {};
    window.MLZoo.diagram = {
        init: init,
        drawPoints: drawPoints,
        drawRegions: drawRegions,
        drawDecisionBoundary: drawDecisionBoundary,
        drawMargin: drawMargin,
        drawSupportVectors: drawSupportVectors,
        clear: clear,
        resetZoom: resetZoom,
        CLASS_COLORS: CLASS_COLORS,
        getScales: function () { return { x: xScale, y: yScale }; },
        getGroup: function () { return g; },
        getSvg: function () { return svg; }
    };
})();
