/* 图的纯函数渲染器 + 浏览器播放器。
 *
 * 纯函数部分（textWidth / layout / renderSVG）不碰 DOM，可以在 Node 里
 * require 后测试。浏览器部分只在 document 存在时运行：读 .ccfig-spec，
 * 把 SVG 画进 .ccfig-stage，并加播放控件、键盘、自动播放和图表悬停。
 */
(function () {
    "use strict";

    /* ------------------------------------------------------------------ *
     * 基础工具
     * ------------------------------------------------------------------ */

    function clamp(value, lo, hi) {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    function esc(text) {
        return String(text).replace(/[&<>"']/g, function (ch) {
            return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
        });
    }

    function attr(text) {
        return esc(text);
    }

    function isCJK(code) {
        return (code >= 0x2e80 && code <= 0x9fff) ||
            (code >= 0x3000 && code <= 0x303f) ||
            (code >= 0x3400 && code <= 0x4dbf) ||
            (code >= 0xf900 && code <= 0xfaff) ||
            (code >= 0xfe30 && code <= 0xfe4f) ||
            (code >= 0xff00 && code <= 0xffef) ||
            (code >= 0x20000 && code <= 0x2fa1f);
    }

    /* 一个字符的估算宽度：汉字/全角 1.0，ASCII 0.6（等宽 0.62），其他 0.6。 */
    function textWidth(text, fontSize, mono) {
        var total = 0;
        var s = String(text);
        for (var i = 0; i < s.length; i++) {
            var code = s.codePointAt(i);
            if (code > 0xffff) i += 1;
            if (isCJK(code)) total += 1.0 * fontSize;
            else if (code < 128) total += (mono ? 0.62 : 0.6) * fontSize;
            else total += 0.6 * fontSize;
        }
        return total;
    }

    function splitLines(text) {
        return String(text === undefined || text === null ? "" : text).split("\n");
    }

    function maxLineWidth(text, fontSize, mono) {
        var lines = splitLines(text);
        var best = 0;
        for (var i = 0; i < lines.length; i++) {
            best = Math.max(best, textWidth(lines[i], fontSize, mono));
        }
        return best;
    }

    function lineCount(text) {
        return splitLines(text).length;
    }

    function inlineSVG(text) {
        var s = String(text);
        var out = "";
        var i = 0;
        while (i < s.length) {
            var j = s.indexOf("`", i);
            if (j < 0) {
                out += esc(s.slice(i));
                break;
            }
            if (j > i) out += esc(s.slice(i, j));
            var k = s.indexOf("`", j + 1);
            if (k < 0) {
                out += esc(s.slice(j));
                break;
            }
            out += '<tspan class="ccfig-code">' + esc(s.slice(j + 1, k)) + "</tspan>";
            i = k + 1;
        }
        return out;
    }

    function textSVG(x, y, text, fontSize, cls, anchor, mono) {
        var lines = splitLines(text);
        var lineHeight = fontSize * 1.22;
        var y0 = y - (lines.length - 1) * lineHeight / 2;
        var out = '<text class="' + (cls || "ccfig-label") + '" x="' + r2(x) + '" y="' + r2(y0) +
            '" font-size="' + r2(fontSize) + '" text-anchor="' + (anchor || "middle") +
            '" dominant-baseline="central"' + (mono ? ' font-family="var(--ccfig-mono)"' : "") + ">";
        for (var i = 0; i < lines.length; i++) {
            out += '<tspan x="' + r2(x) + '" y="' + r2(y0 + i * lineHeight) + '">' +
                inlineSVG(lines[i]) + "</tspan>";
        }
        return out + "</text>";
    }

    function r2(value) {
        return Math.round(value * 100) / 100;
    }

    function colorClass(index) {
        return "ccfig-c" + ((index % 8) + 1);
    }

    function toneClass(tone) {
        return tone ? " ccfig-tone-" + tone : "";
    }

    function addText(texts, text, x, y, fontSize, maxWidth, mono, anchor, meta) {
        var lines = splitLines(text);
        var lineHeight = fontSize * 1.22;
        var blockH = lines.length * lineHeight;
        for (var i = 0; i < lines.length; i++) {
            var item = {
                text: lines[i],
                x: x,
                y: y + (i - (lines.length - 1) / 2) * lineHeight,
                fontSize: fontSize,
                maxWidth: maxWidth,
                mono: !!mono,
                anchor: anchor || "middle"
            };
            if (meta) {
                item.blockId = meta.blockId;
                item.blockH = blockH;
                item.blockTop = y - blockH / 2;
                item.blockBottom = y + blockH / 2;
                if (meta.box) {
                    item.boxX = meta.box.x;
                    item.boxY = meta.box.y;
                    item.boxW = meta.box.w;
                    item.boxH = meta.box.h;
                }
            }
            texts.push(item);
        }
    }

    function svgOpen(width, height, spec, extraClass) {
        /* roomy 的泳道图按 1.1 倍显示（仍受容器宽度限制） */
        var zoom = spec && spec.kind === "seq" && spec.roomy ? 1.1 : 1;
        return '<svg xmlns="http://www.w3.org/2000/svg" class="ccfig-svg' +
            (extraClass ? " " + extraClass : "") + '" viewBox="0 0 ' + r2(width) + " " + r2(height) +
            '" width="' + r2(width) + '" height="' + r2(height) +
            '" style="--ccfig-w:' + r2(width * zoom) + 'px;--ccfig-min:' + r2(width * 0.7) +
            'px" role="img" aria-label="' +
            attr(spec.alt || "") + '">';
    }

    function rectSVG(x, y, w, h, cls, extra) {
        return '<rect class="' + cls + '" x="' + r2(x) + '" y="' + r2(y) + '" width="' +
            r2(w) + '" height="' + r2(h) + '"' + (extra || "") + "/>";
    }

    function arrowHead(x, y, dx, dy, cls) {
        var len = Math.sqrt(dx * dx + dy * dy) || 1;
        var ux = dx / len;
        var uy = dy / len;
        var size = 7;
        var bx = x - ux * size;
        var by = y - uy * size;
        var px = -uy * size * 0.55;
        var py = ux * size * 0.55;
        return '<polygon class="' + cls + '" points="' + r2(x) + "," + r2(y) + " " +
            r2(bx + px) + "," + r2(by + py) + " " + r2(bx - px) + "," + r2(by - py) + '"/>';
    }

    function parseRange(value, limit, name) {
        /* 返回 [start, end]（含端点）；用于 grid 的 r/c。 */
        if (value === "*") return [0, limit - 1];
        if (typeof value === "number") {
            var n = Math.trunc(value);
            return [n, n];
        }
        if (Array.isArray(value)) {
            var lo = limit, hi = -1;
            for (var i = 0; i < value.length; i++) {
                var one = parseRange(value[i], limit, name)[0];
                lo = Math.min(lo, one);
                hi = Math.max(hi, one);
            }
            return [lo, hi];
        }
        var m = /^\s*(-?\d+)\s*-\s*(-?\d+)\s*$/.exec(String(value));
        if (m) return [parseInt(m[1], 10), parseInt(m[2], 10)];
        throw new Error("bad " + name + " range: " + value);
    }

    /* ------------------------------------------------------------------ *
     * seq
     * ------------------------------------------------------------------ */

    function seqOps(step) {
        if (Array.isArray(step.ops)) return step.ops;
        if (step.from !== undefined || step.to !== undefined || step.span !== undefined ||
            step.at !== undefined) return [step];
        return [];
    }

    function layoutSeq(spec) {
        var lanes = spec.lanes || [];
        var steps = spec.steps || [];
        var roomy = !!spec.roomy;  /* 宽松排版：行距、字号、泳道宽度都大一些 */
        var margin = 14;
        var headerH = roomy ? 46 : 42;
        var baseRow = roomy ? 50 : 36;
        var lineH = roomy ? 18 : 16;
        var font = roomy ? 14 : 13;
        var labelFont = roomy ? 13 : 12;
        var laneMin = roomy ? 150 : 110;
        var texts = [];
        var widthScale = 1;

        var widths = [];
        var i;
        for (i = 0; i < lanes.length; i++) {
            widths.push(Math.max(laneMin, maxLineWidth(lanes[i].label || "", labelFont, false) + 24));
        }

        function opTextWidth(op) {
            if (op.text === undefined) return 0;
            return maxLineWidth(op.text, font, false);
        }

        function ensureArrow(i, j, text) {
            var lo = Math.min(i, j);
            var hi = Math.max(i, j);
            var distance = 0;
            for (var k = lo; k < hi; k++) distance += widths[k];
            var need = opTextWidth({ text: text }) + 18;
            if (distance < need) {
                var add = (need - distance) / (hi - lo);
                for (var q = lo; q < hi; q++) widths[q] += add;
            }
        }

        function ensureSpan(idxs, text) {
            var lo = Math.min.apply(null, idxs);
            var hi = Math.max.apply(null, idxs);
            var total = 0;
            for (var k = lo; k <= hi; k++) total += widths[k];
            var need = opTextWidth({ text: text }) + 24;
            if (total < need) {
                var add = (need - total) / (hi - lo + 1);
                for (var q = lo; q <= hi; q++) widths[q] += add;
            }
        }

        for (var pass = 0; pass < 3; pass++) {
            for (var si = 0; si < steps.length; si++) {
                var ops = seqOps(steps[si]);
                for (var oi = 0; oi < ops.length; oi++) {
                    var op = ops[oi];
                    if (op.at !== undefined) {
                        var atIndex = laneIndex(lanes, op.at);
                        widths[atIndex] = Math.max(widths[atIndex], opTextWidth(op) + 20);
                    } else if (op.span !== undefined) {
                        var spanIdxs = op.span.map(function (id) { return laneIndex(lanes, id); });
                        ensureSpan(spanIdxs, op.text || "");
                    } else if (op.from !== undefined && op.to !== undefined) {
                        ensureArrow(laneIndex(lanes, op.from), laneIndex(lanes, op.to), op.text || "");
                    }
                }
            }
        }

        var hasRowLabel = false;
        var labelColW = 0;
        for (var lri = 0; lri < steps.length; lri++) {
            if (steps[lri].label) {
                hasRowLabel = true;
                labelColW = Math.max(labelColW, maxLineWidth(steps[lri].label, 12, false) + 18);
            }
        }
        if (hasRowLabel) labelColW = Math.max(labelColW, 56);
        var rawWidth = widths.reduce(function (a, b) { return a + b; }, 0) +
            margin * 2 + labelColW;
        if (rawWidth > 760) widthScale = 760 / rawWidth;
        if (widthScale !== 1) {
            for (i = 0; i < widths.length; i++) widths[i] *= widthScale;
            margin *= widthScale;
            labelColW *= widthScale;
            headerH *= widthScale;
            baseRow *= widthScale;
            lineH *= widthScale;
            font *= widthScale;
            labelFont *= widthScale;
        }

        var left = [];
        var centers = [];
        var x = margin + labelColW;
        for (i = 0; i < lanes.length; i++) {
            left.push(x);
            centers.push(x + widths[i] / 2);
            x += widths[i];
        }
        var width = x + margin;

        /* 泳道状态：new 从某一步开始，done 到某一步结束。 */
        var startStep = {};
        var statusBefore = {};
        var statusAfter = {};
        var laneStatus = {};
        for (i = 0; i < lanes.length; i++) {
            startStep[lanes[i].id] = 0;
            laneStatus[lanes[i].id] = "running";
        }
        for (var s0 = 0; s0 < steps.length; s0++) {
            var laneChange0 = steps[s0].lane || {};
            for (var lid0 in laneChange0) {
                if (laneChange0[lid0] === "new" && startStep[lid0] === 0) startStep[lid0] = s0;
            }
        }

        var rows = [];
        var yCursor = headerH + 16 * widthScale;
        for (var r = 0; r < steps.length; r++) {
            var rowOps = seqOps(steps[r]);
            var maxLines = 1;
            for (var ri = 0; ri < rowOps.length; ri++) {
                if (rowOps[ri].text !== undefined) {
                    maxLines = Math.max(maxLines, lineCount(rowOps[ri].text));
                }
            }
            var atInfo = {};
            var maxAtH = 0;
            for (var ai0 = 0; ai0 < rowOps.length; ai0++) {
                if (rowOps[ai0].at === undefined) continue;
                var aiLane = laneIndex(lanes, rowOps[ai0].at);
                var atLines = lineCount(rowOps[ai0].text || "");
                var atBW = Math.min(widths[aiLane] - 8,
                    Math.max(maxLineWidth(rowOps[ai0].text || "", font, false) + 20, 48));
                var atBH = 22 + (atLines - 1) * lineH;
                atInfo[aiLane] = { bw: atBW, bh: atBH };
                maxAtH = Math.max(maxAtH, atBH);
            }

            /* 先按节点中心估出箭头标签的 x，再决定标签上下分层。 */
            var arrowSpecs = [];
            for (var as = 0; as < rowOps.length; as++) {
                var aop = rowOps[as];
                if (aop.from === undefined || aop.to === undefined) continue;
                var afi = laneIndex(lanes, aop.from);
                var ati = laneIndex(lanes, aop.to);
                var ax1 = centers[afi];
                var ax2 = centers[ati];
                var adir = ax2 >= ax1 ? 1 : -1;
                if (atInfo[afi]) ax1 = centers[afi] + adir * atInfo[afi].bw / 2;
                if (atInfo[ati]) ax2 = centers[ati] - adir * atInfo[ati].bw / 2;
                var alw = maxLineWidth(aop.text || "", labelFont, false) + 10;
                arrowSpecs.push({
                    op: aop, fi: afi, ti: ati, x1: ax1, x2: ax2,
                    lw: alw, level: 0
                });
            }
            var levels = [];
            for (var ari = 0; ari < arrowSpecs.length; ari++) {
                var arrowSpec = arrowSpecs[ari];  /* 不能叫 spec：var 会覆盖函数参数 spec */
                var level = 0;
                while (true) {
                    if (!levels[level]) levels[level] = [];
                    var cxSpec = (arrowSpec.x1 + arrowSpec.x2) / 2;
                    var overlap = false;
                    for (var lv = 0; lv < levels[level].length; lv++) {
                        var other = levels[level][lv];
                        var otherCx = (other.x1 + other.x2) / 2;
                        if (Math.abs(cxSpec - otherCx) < (arrowSpec.lw + other.lw) / 2 + 2) {
                            overlap = true;
                            break;
                        }
                    }
                    if (!overlap) break;
                    level += 1;
                }
                arrowSpec.level = level;
                levels[level].push(arrowSpec);
            }

            var labH = (roomy ? 19 : 17) * widthScale;
            var levelStep = (roomy ? 21 : 16) * widthScale;  /* 上下错开的标签之间的距离 */
            var aboveBase = maxAtH > 0 ?
                maxAtH / 2 + 2 * widthScale + labH : (roomy ? labH + 5 * widthScale : 18 * widthScale);
            var belowBase = maxAtH > 0 ?
                maxAtH / 2 + 2 * widthScale : (roomy ? 5 : 2) * widthScale;
            var topExtra = 0;
            var bottomExtra = 0;
            for (var exi = 0; exi < arrowSpecs.length; exi++) {
                var exSpec = arrowSpecs[exi];
                if (exSpec.level % 2 === 0) {
                    var aboveR = aboveBase + (exSpec.level / 2) * levelStep;
                    topExtra = Math.max(topExtra, aboveR - baseRow / 2);
                } else {
                    var belowR = belowBase + ((exSpec.level - 1) / 2) * levelStep + labH;
                    bottomExtra = Math.max(bottomExtra, belowR - baseRow / 2);
                }
            }
            topExtra = Math.max(0, topExtra);
            bottomExtra = Math.max(0, bottomExtra);
            var contentH = baseRow + (maxLines - 1) * lineH;
            var rowHeight = topExtra + contentH + bottomExtra;
            var lineY = yCursor + topExtra + contentH / 2;
            var row = {
                index: r,
                top: yCursor,
                height: rowHeight,
                center: lineY,
                ops: [],
                statusBefore: {},
                statusAfter: {}
            };
            for (i = 0; i < lanes.length; i++) row.statusBefore[lanes[i].id] = laneStatus[lanes[i].id];
            var laneChange = steps[r].lane || {};
            for (var lid in laneChange) {
                if (laneChange[lid] === "new") laneStatus[lid] = "running";
                else laneStatus[lid] = laneChange[lid];
            }
            for (i = 0; i < lanes.length; i++) row.statusAfter[lanes[i].id] = laneStatus[lanes[i].id];

            var arrowIndex = 0;
            for (var oi2 = 0; oi2 < rowOps.length; oi2++) {
                var op2 = rowOps[oi2];
                var tone = op2.tone || "";
                if (op2.at !== undefined) {
                    var ai = laneIndex(lanes, op2.at);
                    var info = atInfo[ai];
                    row.ops.push({
                        type: "at", lane: ai, x: centers[ai] - info.bw / 2,
                        y: lineY - info.bh / 2, w: info.bw, h: info.bh,
                        text: op2.text || "", font: font, tone: tone
                    });
                    addText(texts, op2.text || "", centers[ai], lineY, font,
                        info.bw - 10, false, "middle",
                        { blockId: "seq:" + r + ":" + ai + ":at", box: row.ops[row.ops.length - 1] });
                } else if (op2.span !== undefined) {
                    var sidx = op2.span.map(function (id) { return laneIndex(lanes, id); });
                    var slo = Math.min.apply(null, sidx);
                    var shi = Math.max.apply(null, sidx);
                    var sx1 = left[slo] + 3;
                    var sx2 = left[shi] + widths[shi] - 3;
                    row.ops.push({
                        type: "span", x: sx1, y: lineY - 8, w: sx2 - sx1, h: 16,
                        text: op2.text || "", font: Math.max(11, font - 1), tone: tone
                    });
                    addText(texts, op2.text || "", (sx1 + sx2) / 2, lineY,
                        Math.max(11, font - 1), sx2 - sx1 - 10, false, "middle",
                        { blockId: "seq:" + r + ":span", box: row.ops[row.ops.length - 1] });
                } else if (op2.from !== undefined && op2.to !== undefined) {
                    var aspec = arrowSpecs[arrowIndex++];
                    var labelY;
                    if (aspec.level % 2 === 0) {
                        labelY = lineY - aboveBase - (aspec.level / 2) * levelStep;
                    } else {
                        labelY = lineY + belowBase + ((aspec.level - 1) / 2) * levelStep;
                    }
                    var labelX = (aspec.x1 + aspec.x2) / 2 - aspec.lw / 2;
                    row.ops.push({
                        type: "arrow", x1: aspec.x1, y1: lineY, x2: aspec.x2, y2: lineY,
                        label: {
                            x: labelX, y: labelY, w: aspec.lw, h: labH,
                            text: op2.text || "", cx: (aspec.x1 + aspec.x2) / 2,
                            cy: labelY + labH / 2, level: aspec.level
                        },
                        font: labelFont, tone: tone, dashed: !!op2.dashed
                    });
                    addText(texts, op2.text || "", (aspec.x1 + aspec.x2) / 2,
                        labelY + labH / 2, labelFont, aspec.lw - 8, false, "middle");
                }
            }
            if (steps[r].label) {
                addText(texts, steps[r].label, margin + labelColW - 8, lineY,
                    labelFont, Math.max(20, labelColW - 12), false, "end");
            }
            rows.push(row);
            yCursor += rowHeight;
        }
        var lastBottom = yCursor;

        var state = spec.state || [];
        var stateCells = [];
        var stateHeight = 0;
        if (state.length) {
            var panelY = lastBottom + 14 * widthScale;
            var stateFont = Math.max(11, 12 * widthScale);
            var gap = 6;
            var cellH = 22 * widthScale;
            var cx = margin;
            var cy = panelY;
            for (i = 0; i < state.length; i++) {
                var maxValue = state[i].value === undefined ? "" : String(state[i].value);
                for (var sr = 0; sr < steps.length; sr++) {
                    var set = steps[sr].set || {};
                    // 按显示宽度比较：“未设置”和“NEW”一样是 3 个字符，但中文宽得多
                    if (set[state[i].id] !== undefined &&
                        textWidth(String(set[state[i].id]), stateFont, false) > textWidth(maxValue, stateFont, false)) {
                        maxValue = String(set[state[i].id]);
                    }
                }
                var label = (state[i].label || state[i].id) + " = " + maxValue;
                var cellW = Math.min(width - margin * 2, textWidth(label, stateFont, false) + 18);
                if (cx + cellW > width - margin && cx > margin) {
                    cx = margin;
                    cy += cellH + gap;
                }
                stateCells.push({
                    id: state[i].id, label: state[i].label || state[i].id,
                    x: cx, y: cy, w: cellW, h: cellH, font: stateFont
                });
                addText(texts, label, cx + cellW / 2, cy + cellH / 2,
                    stateFont, cellW - 8, false, "middle",
                    { blockId: "seq:state:" + state[i].id, box: stateCells[stateCells.length - 1] });
                cx += cellW + gap;
            }
            stateHeight = (cy + cellH) - panelY;
        }

        var height = lastBottom + (state.length ? 14 * widthScale + stateHeight + 10 * widthScale : 12 * widthScale);

        var arrowLabels = [];
        for (var rr = 0; rr < rows.length; rr++) {
            for (var oo = 0; oo < rows[rr].ops.length; oo++) {
                var item = rows[rr].ops[oo];
                if (item.type === "arrow") {
                    arrowLabels.push({
                        x: item.label.x, y: item.label.y, w: item.label.w, h: item.label.h,
                        text: item.label.text, step: rr
                    });
                }
            }
        }

        return {
            kind: "seq", width: width, height: height, margin: margin,
            headerH: headerH, lanes: lanes, laneWidths: widths, left: left, centers: centers,
            rows: rows, lastBottom: lastBottom, state: state, stateCells: stateCells,
            stateFont: stateHeight ? Math.max(11, 12 * widthScale) : 12,
            font: font, labelFont: labelFont, lineH: lineH, scale: widthScale,
            startStep: startStep, statusBefore: statusBefore, statusAfter: statusAfter,
            arrowLabels: arrowLabels, labelColW: labelColW, hasRowLabel: hasRowLabel,
            texts: texts
        };
    }

    function laneIndex(lanes, id) {
        for (var i = 0; i < lanes.length; i++) {
            if (lanes[i].id === id) return i;
        }
        throw new Error("unknown lane: " + id);
    }

    /* ------------------------------------------------------------------ *
     * grid
     * ------------------------------------------------------------------ */

    function bracketRange(value, limit) {
        return parseRange(value, limit, "column");
    }

    function cellFontFor(value, cell) {
        if (value === null || value === undefined || String(value) === "") return 10;
        var units = textWidth(String(value), 1, true);
        return Math.min(10, Math.max(5, (cell - 5) / Math.max(units, 0.1)));
    }

    function layoutGrid(spec) {
        var rows = spec.rows || [];
        var cols = spec.cols || 0;
        var margin = 12;
        var texts = [];
        var cell = cols > 20 ? 22 : 30;
        var rowLabelW = 52;
        for (var i = 0; i < rows.length; i++) {
            rowLabelW = Math.max(rowLabelW, maxLineWidth(rows[i].label || "", 12, false) + 18);
        }
        var brackets = spec.brackets || [];
        var topBrackets = brackets.filter(function (b) { return !b.below; });
        var bottomBrackets = brackets.filter(function (b) { return b.below; });
        var topBracketH = topBrackets.length ? 30 : 0;
        var bottomBracketH = bottomBrackets.length ? 30 : 0;

        var width = margin * 2 + rowLabelW + cols * cell;
        if (width > 760) {
            cell = Math.max(16, (760 - margin * 2 - rowLabelW) / cols);
            width = margin * 2 + rowLabelW + cols * cell;
        }
        var top = margin + topBracketH + 20;
        var gridW = cols * cell;
        var gridH = rows.length * cell;
        var legend = spec.legend || [];
        var legendFont = 11;
        var legendItems = [];
        var legendX = margin;
        var legendY = top + gridH + bottomBracketH + 14;
        var legendRowH = 20;
        var legendW = width - margin * 2;
        for (i = 0; i < legend.length; i++) {
            var labelW = textWidth(legend[i].label || legend[i].key, legendFont, false);
            var itemW = 16 + labelW + 16;
            if (legendX + itemW > margin + legendW && legendX > margin) {
                legendX = margin;
                legendY += legendRowH;
            }
            legendItems.push({
                key: legend[i].key, label: legend[i].label || legend[i].key,
                index: i, x: legendX, y: legendY, w: itemW
            });
            addText(texts, legend[i].label || legend[i].key, legendX + 16,
                legendY + 10, legendFont, labelW + 2, false, "start");
            legendX += itemW;
        }
        var legendH = legend.length ? (legendY - (top + gridH + bottomBracketH + 14) + legendRowH) : 0;

        var colLabels = [];
        if (spec.colLabels === "index") {
            for (i = 0; i < cols; i++) colLabels.push(String(i));
        } else if (Array.isArray(spec.colLabels)) {
            colLabels = spec.colLabels;
        }

        var colX = function (c) { return margin + rowLabelW + c * cell; };
        var rowY = function (r) { return top + r * cell; };

        var bracketLayout = [];
        for (i = 0; i < brackets.length; i++) {
            var br = brackets[i];
            var range = bracketRange(br.c, cols);
            var bx1 = colX(Math.max(0, range[0]));
            var bx2 = colX(Math.min(cols - 1, range[1])) + cell;
            var by;
            if (br.below) {
                by = top + gridH + 8;
            } else {
                by = margin + topBracketH - 10;
            }
            bracketLayout.push({
                x1: bx1, x2: bx2, y: by, below: !!br.below,
                label: br.label || "", font: 11
            });
            addText(texts, br.label || "", (bx1 + bx2) / 2,
                br.below ? by + 18 : by - 9, 11, bx2 - bx1 - 4, false, "middle");
        }

        if (colLabels.length) {
            for (i = 0; i < cols; i++) {
                addText(texts, colLabels[i] === undefined ? "" : String(colLabels[i]),
                    colX(i) + cell / 2, top - 8, 10, cell - 2, true, "middle");
            }
        }
        for (i = 0; i < rows.length; i++) {
            addText(texts, rows[i].label || "", margin + rowLabelW - 8,
                rowY(i) + cell / 2, 12, rowLabelW - 12, false, "end");
        }

        var cells = [];
        var initial = spec.cells || [];
        for (var r = 0; r < rows.length; r++) {
            cells.push([]);
            for (var c = 0; c < cols; c++) {
                var value = initial[r] && initial[r][c] !== undefined ? initial[r][c] : null;
                var cellFont = cellFontFor(value, cell);
                if (value !== null && value !== undefined && String(value) !== "") {
                    addText(texts, String(value), colX(c) + cell / 2, rowY(r) + cell / 2,
                        cellFont, cell - 3, true, "middle",
                        { blockId: "grid:" + r + ":" + c, box: { x: colX(c), y: rowY(r), w: cell, h: cell } });
                }
                cells[r].push({ r: r, c: c, x: colX(c), y: rowY(r), w: cell, h: cell,
                    text: value === undefined ? null : value, font: cellFont });
            }
        }

        /* paint 改写的文字也要参与宽度检查。 */
        for (var psi = 0; psi < (spec.steps || []).length; psi++) {
            var paintsForText = spec.steps[psi].paint || [];
            for (var pti = 0; pti < paintsForText.length; pti++) {
                var pt = paintsForText[pti];
                if (pt.text === undefined || pt.text === null) continue;
                var pr = parseRange(pt.r, rows.length, "row");
                var pc = parseRange(pt.c, cols, "column");
                for (var pyr = pr[0]; pyr <= pr[1]; pyr++) {
                    for (var pxc = pc[0]; pxc <= pc[1]; pxc++) {
                        if (pyr < 0 || pyr >= rows.length || pxc < 0 || pxc >= cols) continue;
                        addText(texts, String(pt.text), colX(pxc) + cell / 2,
                            rowY(pyr) + cell / 2, cellFontFor(pt.text, cell), cell - 3,
                            true, "middle",
                            { blockId: "grid:" + pyr + ":" + pxc,
                              box: { x: colX(pxc), y: rowY(pyr), w: cell, h: cell } });
                    }
                }
            }
        }

        var height = top + gridH + (legendH ? bottomBracketH + 14 + legendH : bottomBracketH) + margin;

        return {
            kind: "grid", width: width, height: height, margin: margin,
            cell: cell, rowLabelW: rowLabelW, top: top, gridW: gridW, gridH: gridH,
            rows: rows, cols: cols, colX: colX, rowY: rowY, cells: cells,
            colLabels: colLabels, brackets: bracketLayout, legend: legendItems,
            legendFont: legendFont, texts: texts
        };
    }

    /* ------------------------------------------------------------------ *
     * flow
     * ------------------------------------------------------------------ */

    function pointOnRect(rect, targetX, targetY) {
        var cx = rect.x + rect.w / 2;
        var cy = rect.y + rect.h / 2;
        var dx = targetX - cx;
        var dy = targetY - cy;
        if (Math.abs(dx) < 1e-9 && Math.abs(dy) < 1e-9) return { x: cx, y: cy };
        var sx = dx ? (rect.w / 2) / Math.abs(dx) : Infinity;
        var sy = dy ? (rect.h / 2) / Math.abs(dy) : Infinity;
        var s = Math.min(sx, sy);
        return { x: cx + dx * s, y: cy + dy * s };
    }

    function polylineLength(points) {
        var total = 0;
        for (var i = 1; i < points.length; i++) {
            total += Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
        }
        return total;
    }

    function pointAt(points, fraction) {
        var total = polylineLength(points);
        if (total <= 0) return { x: points[0].x, y: points[0].y };
        var target = total * fraction;
        var walked = 0;
        for (var i = 1; i < points.length; i++) {
            var dx = points[i].x - points[i - 1].x;
            var dy = points[i].y - points[i - 1].y;
            var seg = Math.hypot(dx, dy);
            if (walked + seg >= target) {
                var t = seg ? (target - walked) / seg : 0;
                return { x: points[i - 1].x + dx * t, y: points[i - 1].y + dy * t };
            }
            walked += seg;
        }
        return { x: points[points.length - 1].x, y: points[points.length - 1].y };
    }

    function pointAtTangent(points, fraction) {
        var total = polylineLength(points);
        if (total <= 0) {
            return { x: points[0].x, y: points[0].y, dx: 1, dy: 0 };
        }
        var target = total * fraction;
        var walked = 0;
        for (var i = 1; i < points.length; i++) {
            var dx = points[i].x - points[i - 1].x;
            var dy = points[i].y - points[i - 1].y;
            var seg = Math.hypot(dx, dy);
            if (walked + seg >= target) {
                var t = seg ? (target - walked) / seg : 0;
                return {
                    x: points[i - 1].x + dx * t, y: points[i - 1].y + dy * t,
                    dx: dx, dy: dy
                };
            }
            walked += seg;
        }
        var n = points.length;
        return {
            x: points[n - 1].x, y: points[n - 1].y,
            dx: points[n - 1].x - points[n - 2].x,
            dy: points[n - 1].y - points[n - 2].y
        };
    }

    function segmentIntersectsRect(a, b, rect, pad) {
        pad = pad === undefined ? 1.5 : pad;
        var xmin = rect.x + pad;
        var xmax = rect.x + rect.w - pad;
        var ymin = rect.y + pad;
        var ymax = rect.y + rect.h - pad;
        var dx = b.x - a.x;
        var dy = b.y - a.y;
        var p = [-dx, dx, -dy, dy];
        var q = [a.x - xmin, xmax - a.x, a.y - ymin, ymax - a.y];
        var t0 = 0;
        var t1 = 1;
        for (var i = 0; i < 4; i++) {
            if (p[i] === 0) {
                if (q[i] < 0) return false;
            } else {
                var t = q[i] / p[i];
                if (p[i] < 0) {
                    if (t > t1) return false;
                    if (t > t0) t0 = t;
                } else {
                    if (t < t0) return false;
                    if (t < t1) t1 = t;
                }
            }
        }
        return t0 <= t1;
    }

    function orientation(a, b, c) {
        return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    }

    function segmentsCross(a, b, c, d) {
        var eps = 1e-7;
        var d1 = orientation(a, b, c);
        var d2 = orientation(a, b, d);
        var d3 = orientation(c, d, a);
        var d4 = orientation(c, d, b);
        return (((d1 > eps && d2 < -eps) || (d1 < -eps && d2 > eps)) &&
            ((d3 > eps && d4 < -eps) || (d3 < -eps && d4 > eps)));
    }

    function rectsOverlap(a, b, eps) {
        eps = eps === undefined ? 0.01 : eps;
        return a.x < b.x + b.w - eps && b.x < a.x + a.w - eps &&
            a.y < b.y + b.h - eps && b.y < a.y + a.h - eps;
    }

    function layoutFlow(spec) {
        var grid = spec.grid || [1, 1];
        var declaredCols = grid[0];
        var declaredRows = grid[1];
        var cols = declaredCols;
        var rows = declaredRows;
        var gapX = 56;
        var gapY = 48;
        var margin = 16;
        var font = 13;
        var subFont = 11;
        var labelFont = 11;
        var bandFont = 12;
        var slotFont = 10;
        var texts = [];
        var nodesIn = spec.nodes || [];
        var edgesIn = spec.edges || [];
        var maxEdgeLabelW = 0;
        for (var elw = 0; elw < edgesIn.length; elw++) {
            if (edgesIn[elw].label) {
                maxEdgeLabelW = Math.max(maxEdgeLabelW,
                    maxLineWidth(edgesIn[elw].label, labelFont, false) + 10);
            }
        }
        gapX = Math.max(gapX, maxEdgeLabelW + 16);
        var bandsIn = spec.bands || [];
        var usedCols = {};
        var usedRows = {};
        for (var uci = 0; uci < nodesIn.length; uci++) {
            var ucn = nodesIn[uci];
            var uca = ucn.at || [0, 0];
            var ucs = ucn.span || [1, 1];
            for (var ucc = uca[0]; ucc < uca[0] + ucs[0]; ucc++) usedCols[ucc] = true;
            for (var ucr = uca[1]; ucr < uca[1] + ucs[1]; ucr++) usedRows[ucr] = true;
        }
        var colMap = {};
        var rowMap = {};
        var mappedCols = 0;
        var mappedRows = 0;
        for (var dc = 0; dc < declaredCols; dc++) {
            if (usedCols[dc]) { colMap[dc] = mappedCols++; }
        }
        for (var dr = 0; dr < declaredRows; dr++) {
            if (usedRows[dr]) { rowMap[dr] = mappedRows++; }
        }
        if (mappedCols === 0) { mappedCols = 1; colMap[0] = 0; }
        if (mappedRows === 0) { mappedRows = 1; rowMap[0] = 0; }
        cols = mappedCols;
        rows = mappedRows;
        var mappedNodes = [];
        for (var mni = 0; mni < nodesIn.length; mni++) {
            var mn = nodesIn[mni];
            var ma = mn.at || [0, 0];
            var ms = mn.span || [1, 1];
            var mapped = {};
            for (var mk in mn) mapped[mk] = mn[mk];
            mapped.at = [colMap[ma[0]], rowMap[ma[1]]];
            mappedNodes.push(mapped);
        }
        nodesIn = mappedNodes;
        var bands = [];
        for (var bi0 = 0; bi0 < bandsIn.length; bi0++) {
            var b0 = bandsIn[bi0];
            var br = b0.rows || [0, 0];
            var bRows = [];
            for (var bri = br[0]; bri <= br[1]; bri++) {
                if (rowMap[bri] !== undefined) bRows.push(rowMap[bri]);
            }
            if (bRows.length) {
                bands.push({ label: b0.label, rows: [Math.min.apply(null, bRows), Math.max.apply(null, bRows)] });
            }
        }
        var bandW = 0;
        for (var b = 0; b < bands.length; b++) {
            bandW = Math.max(bandW, maxLineWidth(bands[b].label || "", bandFont, false) + 22);
        }

        var queueContents = {};
        var queueWidth = {};
        var subWidths = {};
        var subLinesByNode = {};
        for (var si = 0; si < (spec.steps || []).length; si++) {
            var qmap = spec.steps[si].queue || {};
            for (var qid in qmap) {
                queueContents[qid] = qmap[qid];
                for (var qi = 0; qi < qmap[qid].length; qi++) {
                    queueWidth[qid] = Math.max(queueWidth[qid] || 0,
                        textWidth(String(qmap[qid][qi]), 10, false) + 22);
                }
            }
            var smap = spec.steps[si].set || {};
            for (var sid0 in smap) {
                subWidths[sid0] = Math.max(subWidths[sid0] || 0,
                    maxLineWidth(smap[sid0], subFont, false));
                subLinesByNode[sid0] = Math.max(subLinesByNode[sid0] || 0,
                    lineCount(smap[sid0]));
            }
        }
        for (var ni0 = 0; ni0 < nodesIn.length; ni0++) {
            if (nodesIn[ni0].sub) {
                subWidths[nodesIn[ni0].id] = Math.max(subWidths[nodesIn[ni0].id] || 0,
                    maxLineWidth(nodesIn[ni0].sub, subFont, false));
                subLinesByNode[nodesIn[ni0].id] = Math.max(subLinesByNode[nodesIn[ni0].id] || 0,
                    lineCount(nodesIn[ni0].sub));
            }
        }

        function recShape(node) {
            return node.shape || "box";
        }

        function nodeSize(node) {
            var lw = textWidth(node.label || "", font, false);
            var sw = subWidths[node.id] || 0;
            var labelLines = lineCount(node.label || "");
            var subLines = subLinesByNode[node.id] || 0;
            var labelH = labelLines * font * 1.22;
            var subH = subLines * subFont * 1.22;
            var contentH = labelH + (subLines ? 4 + subH : 0);
            var w = Math.max(76, Math.max(lw, sw) + 26);
            var h = Math.max(34, contentH + 16);
            if (node.shape === "queue") {
                var slots = node.slots || 4;
                w = Math.max(w, slots * 22 + 12);
                h = Math.max(h, 8 + labelH + (subLines ? 4 + subH : 0) + 6 + 20 + 8);
            } else if (node.shape === "store") {
                h = Math.max(h, 44);
            } else if (node.shape === "note") {
                w = Math.max(w, lw + 8);
                h = Math.max(24, contentH + 12);
            }
            w = Math.max(w, queueWidth[node.id] || 0);
            return {
                w: w, h: h, labelLines: labelLines, subLines: subLines,
                labelH: labelH, subH: subH, contentH: contentH
            };
        }

        var colW = [];
        var rowH = [];
        for (var c = 0; c < cols; c++) colW.push(76);
        for (var r = 0; r < rows; r++) rowH.push(40);
        for (var ni = 0; ni < nodesIn.length; ni++) {
            var nd = nodesIn[ni];
            var size = nodeSize(nd);
            var at = nd.at || [0, 0];
            var span = nd.span || [1, 1];
            if (span[0] === 1) colW[at[0]] = Math.max(colW[at[0]], size.w);
            if (span[1] === 1) rowH[at[1]] = Math.max(rowH[at[1]], size.h);
        }
        for (var pass = 0; pass < 3; pass++) {
            for (var nj = 0; nj < nodesIn.length; nj++) {
                var n2 = nodesIn[nj];
                var sz = nodeSize(n2);
                var a2 = n2.at || [0, 0];
                var sp = n2.span || [1, 1];
                var haveW = 0;
                for (var cc = a2[0]; cc < a2[0] + sp[0]; cc++) haveW += colW[cc];
                haveW += gapX * (sp[0] - 1);
                if (haveW < sz.w) {
                    var addW = (sz.w - haveW) / sp[0];
                    for (var c2 = a2[0]; c2 < a2[0] + sp[0]; c2++) colW[c2] += addW;
                }
                var haveH = 0;
                for (var rr = a2[1]; rr < a2[1] + sp[1]; rr++) haveH += rowH[rr];
                haveH += gapY * (sp[1] - 1);
                if (haveH < sz.h) {
                    var addH = (sz.h - haveH) / sp[1];
                    for (var r2 = a2[1]; r2 < a2[1] + sp[1]; r2++) rowH[r2] += addH;
                }
            }
        }

        var width = margin * 2 + bandW + colW.reduce(function (a, b2) { return a + b2; }, 0) +
            gapX * (cols - 1);
        var height = margin * 2 + rowH.reduce(function (a, b2) { return a + b2; }, 0) +
            gapY * (rows - 1);
        if (width > 760) {
            var scale = 760 / width;
            width = 760;
            for (var cs = 0; cs < colW.length; cs++) colW[cs] *= scale;
            for (var rs = 0; rs < rowH.length; rs++) rowH[rs] *= scale;
            bandW *= scale;
            margin *= scale;
            gapX *= scale;
            gapY *= scale;
            font *= scale;
            subFont *= scale;
            labelFont *= scale;
            bandFont *= scale;
            slotFont *= scale;
            height = margin * 2 + rowH.reduce(function (a, b2) { return a + b2; }, 0) +
                gapY * (rows - 1);
        }

        var colStart = [];
        var xx = margin + bandW;
        for (c = 0; c < cols; c++) {
            colStart.push(xx);
            xx += colW[c] + gapX;
        }
        var rowStart = [];
        var yy = margin;
        for (r = 0; r < rows; r++) {
            rowStart.push(yy);
            yy += rowH[r] + gapY;
        }

        var nodesById = {};
        var nodeRects = [];
        var nodeBlocks = [];
        for (ni = 0; ni < nodesIn.length; ni++) {
            var node = nodesIn[ni];
            var a = node.at || [0, 0];
            var s = node.span || [1, 1];
            var nx = colStart[a[0]];
            var ny = rowStart[a[1]];
            var nw = 0;
            var nh = 0;
            for (c = a[0]; c < a[0] + s[0]; c++) nw += colW[c];
            nw += gapX * (s[0] - 1);
            for (r = a[1]; r < a[1] + s[1]; r++) nh += rowH[r];
            nh += gapY * (s[1] - 1);
            var metrics = nodeSize(node);
            var labelH = metrics.labelH;
            var subH = metrics.subH;
            var contentH = metrics.contentH;
            var labelY;
            var subY;
            var slotY;
            if (recShape(node) === "queue") {
                labelY = ny + 8 + labelH / 2;
                subY = ny + 8 + labelH + 4 + subH / 2;
                slotY = ny + 8 + labelH + (subH ? 4 + subH : 0) + 6;
            } else {
                var contentTop = ny + (nh - contentH) / 2;
                labelY = contentTop + labelH / 2;
                subY = contentTop + labelH + 4 + subH / 2;
                slotY = 0;
            }
            var rec = {
                id: node.id, label: node.label || "", sub: node.sub || "",
                shape: recShape(node), slots: node.slots || 4,
                hidden: !!node.hidden, x: nx, y: ny, w: nw, h: nh,
                font: font, subFont: subFont, queue: node.id,
                labelY: labelY, subY: subY, slotY: slotY,
                labelH: labelH, subH: subH, labelLines: metrics.labelLines,
                subLines: metrics.subLines
            };
            nodesById[node.id] = rec;
            nodeRects.push(rec);
            nodeBlocks.push({
                nodeId: rec.id, block: "label", x: nx, y: labelY - labelH / 2,
                w: nw, h: labelH
            });
            addText(texts, rec.label, nx + nw / 2, labelY, font, nw - 16, false, "middle",
                { blockId: rec.id + ":label", box: rec });
            if (rec.sub) {
                nodeBlocks.push({
                    nodeId: rec.id, block: "sub", x: nx, y: subY - subH / 2,
                    w: nw, h: subH
                });
                addText(texts, rec.sub, nx + nw / 2, subY, subFont, nw - 16, false, "middle",
                    { blockId: rec.id + ":sub", box: rec });
            }
            if (rec.shape === "queue") {
                var slotW = (nw - 12) / rec.slots;
                for (var sl = 0; sl < rec.slots; sl++) {
                    addText(texts, "", nx + 6 + slotW * (sl + 0.5), slotY + 10, slotFont,
                        slotW - 4, false, "middle");
                }
            }
        }

        /* 所有步骤里出现过的 sub / 队列内容都参与宽度检查。 */
        for (si = 0; si < (spec.steps || []).length; si++) {
            var stepForText = spec.steps[si] || {};
            var setForText = stepForText.set || {};
            for (var setNid in setForText) {
                var setNode = nodesById[setNid];
                if (!setNode) continue;
                addText(texts, setForText[setNid], setNode.x + setNode.w / 2,
                    setNode.subY, subFont, setNode.w - 16, false, "middle",
                    { blockId: setNode.id + ":sub", box: setNode });
            }
            var queueForText = stepForText.queue || {};
            for (var queueNid in queueForText) {
                var queueNode = nodesById[queueNid];
                if (!queueNode || queueNode.shape !== "queue") continue;
                var textSlotW = (queueNode.w - 12) / queueNode.slots;
                for (var qti = 0; qti < queueForText[queueNid].length; qti++) {
                    addText(texts, queueForText[queueNid][qti],
                        queueNode.x + 6 + textSlotW * (qti + 0.5), queueNode.slotY + 10,
                        10, textSlotW - 4, false, "middle");
                }
            }
        }

        var bandLayout = [];
        for (b = 0; b < bands.length; b++) {
            var br0 = bands[b].rows || [0, 0];
            var y0 = Math.max(margin, rowStart[br0[0]] - gapY / 2);
            var y1 = rowStart[br0[1]] + rowH[br0[1]] + gapY / 2;
            bandLayout.push({
                label: bands[b].label || "", x: margin, y: y0,
                w: width - margin * 2, h: Math.min(height - margin, y1) - y0, index: b
            });
            addText(texts, bands[b].label || "", margin + 6, (y0 + Math.min(height - margin, y1)) / 2,
                bandFont, Math.max(20, bandW - 12), false, "start");
        }

        var edgesById = {};
        var edgeLayout = [];
        var validEdges = [];
        var pairGroups = {};
        for (var eidx = 0; eidx < edgesIn.length; eidx++) {
            var ein = edgesIn[eidx];
            if (!nodesById[ein.from] || !nodesById[ein.to]) continue;
            var pkey = [ein.from, ein.to].sort().join("|");
            if (!pairGroups[pkey]) pairGroups[pkey] = [];
            pairGroups[pkey].push(ein);
            validEdges.push(ein);
        }
        var parallelIndex = {};
        var parallelCount = {};
        var pairKeyOf = {};
        for (var pk in pairGroups) {
            var group = pairGroups[pk];
            group.sort(function (a, b) { return a.id < b.id ? -1 : (a.id > b.id ? 1 : 0); });
            for (var gi = 0; gi < group.length; gi++) {
                parallelIndex[group[gi].id] = gi;
                parallelCount[group[gi].id] = group.length;
                pairKeyOf[group[gi].id] = pk;
            }
        }

        function chooseSides(edge, route) {
            var from = nodesById[edge.from];
            var to = nodesById[edge.to];
            var dx = (to.x + to.w / 2) - (from.x + from.w / 2);
            var dy = (to.y + to.h / 2) - (from.y + from.h / 2);
            var fs = edge.fromSide;
            var ts = edge.toSide;
            if (!fs) {
                if (route === "hv") fs = dx >= 0 ? "right" : "left";
                else if (route === "vh") fs = dy >= 0 ? "bottom" : "top";
                else if (Math.abs(dx) >= Math.abs(dy)) fs = dx >= 0 ? "right" : "left";
                else fs = dy >= 0 ? "bottom" : "top";
            }
            if (!ts) {
                if (route === "hv") ts = dx >= 0 ? "left" : "right";
                else if (route === "vh") ts = dy >= 0 ? "top" : "bottom";
                else if (Math.abs(dx) >= Math.abs(dy)) ts = dx >= 0 ? "left" : "right";
                else ts = dy >= 0 ? "top" : "bottom";
            }
            return { fromSide: fs, toSide: ts };
        }

        function sideKey(nodeId, side) {
            return nodeId + "|" + side;
        }

        function portPoint(node, side, index, count) {
            var pad = 3;
            if (side === "left" || side === "right") {
                var y = node.y + pad + (node.h - pad * 2) * (index + 1) / (count + 1);
                return { x: side === "left" ? node.x : node.x + node.w, y: y };
            }
            var x = node.x + pad + (node.w - pad * 2) * (index + 1) / (count + 1);
            return { x: x, y: side === "top" ? node.y : node.y + node.h };
        }

        function buildAssignment(baseRoute) {
            var assignment = [];
            for (var ai = 0; ai < validEdges.length; ai++) {
                var edge = validEdges[ai];
                var route = edge.route && edge.route !== "auto" ? edge.route : baseRoute;
                var sides = chooseSides(edge, route);
                assignment.push({
                    edge: edge, route: route,
                    fromSide: sides.fromSide, toSide: sides.toSide
                });
            }
            return assignment;
        }

        function buildPorts(assignment) {
            var sides = {};
            for (var ai = 0; ai < assignment.length; ai++) {
                var a = assignment[ai];
                var fkey = sideKey(a.edge.from, a.fromSide);
                var tkey = sideKey(a.edge.to, a.toSide);
                if (!sides[fkey]) sides[fkey] = [];
                if (!sides[tkey]) sides[tkey] = [];
                sides[fkey].push({ edge: a.edge, end: "from", pi: parallelIndex[a.edge.id] || 0, pk: pairKeyOf[a.edge.id] || "" });
                sides[tkey].push({ edge: a.edge, end: "to", pi: parallelIndex[a.edge.id] || 0, pk: pairKeyOf[a.edge.id] || "" });
            }
            var ports = {};
            for (var key in sides) {
                var list = sides[key];
                // 按另一端节点在这一侧方向上的位置排序，接入点的先后才和节点的排列一致，线不交叉
                list.forEach(function (it) {
                    var a0 = assignment.filter(function (x) { return x.edge === it.edge; })[0];
                    var side = it.end === "from" ? a0.fromSide : a0.toSide;
                    var other = nodesById[it.end === "from" ? it.edge.to : it.edge.from];
                    it.pos = !other ? 0 : (side === "top" || side === "bottom") ? other.x + other.w / 2 : other.y + other.h / 2;
                });
                list.sort(function (a, b) {
                    if (Math.abs(a.pos - b.pos) > 0.5) return a.pos - b.pos;
                    if (a.pk !== b.pk) return a.pk < b.pk ? -1 : 1;
                    if (a.pi !== b.pi) return a.pi - b.pi;
                    return a.edge.id < b.edge.id ? -1 : (a.edge.id > b.edge.id ? 1 : 0);
                });
                for (var li = 0; li < list.length; li++) {
                    var item = list[li];
                    var node = nodesById[item.edge[item.end]];
                    var side = item.end === "from" ?
                        assignment.filter(function (x) { return x.edge === item.edge; })[0].fromSide :
                        assignment.filter(function (x) { return x.edge === item.edge; })[0].toSide;
                    if (!ports[item.edge.id]) ports[item.edge.id] = {};
                    ports[item.edge.id][item.end] = portPoint(node, side, li, list.length);
                }
            }
            return ports;
        }

        function buildPath(a, ports) {
            var p1 = ports[a.edge.id].from;
            var p2 = ports[a.edge.id].to;
            var count = parallelCount[a.edge.id] || 1;
            var pi = parallelIndex[a.edge.id] || 0;
            var off = (pi - (count - 1) / 2) * 10;
            var sideGap = 20;
            var midSide = (p1.x + p2.x) / 2;
            if (a.fromSide === "bottom" && a.toSide === "bottom") {
                var downY = Math.max(p1.y, p2.y) + sideGap + off;
                return [p1, { x: p1.x, y: downY }, { x: midSide, y: downY },
                    { x: p2.x, y: downY }, p2];
            }
            if (a.fromSide === "top" && a.toSide === "top") {
                var upY = Math.min(p1.y, p2.y) - sideGap + off;
                return [p1, { x: p1.x, y: upY }, { x: midSide, y: upY },
                    { x: p2.x, y: upY }, p2];
            }
            if (a.fromSide === "left" && a.toSide === "left") {
                var leftX = Math.min(p1.x, p2.x) - sideGap + off;
                var midLeftY = (p1.y + p2.y) / 2;
                return [p1, { x: leftX, y: p1.y }, { x: leftX, y: midLeftY },
                    { x: leftX, y: p2.y }, p2];
            }
            if (a.fromSide === "right" && a.toSide === "right") {
                var rightX = Math.max(p1.x, p2.x) + sideGap + off;
                var midRightY = (p1.y + p2.y) / 2;
                return [p1, { x: rightX, y: p1.y }, { x: rightX, y: midRightY },
                    { x: rightX, y: p2.y }, p2];
            }
            if (a.route === "hv") {
                var mids = [(p1.x + p2.x) / 2 + off];
                for (var hc = 0; hc < cols - 1; hc++) {
                    mids.push(colStart[hc] + colW[hc] + gapX / 2);
                }
                mids.push(margin + 4);
                mids.push(width - margin - 4);
                var bestH = null;
                var bestHS = Infinity;
                for (var hmi = 0; hmi < mids.length; hmi++) {
                    var hx = mids[hmi];
                    var hp = [p1, { x: hx, y: p1.y }, { x: hx, y: p2.y }, p2];
                    var hs = nodeHits(a.edge, hp) * 1000 + pathLength(hp) * 0.01;
                    if (hs < bestHS) { bestHS = hs; bestH = hp; }
                }
                return bestH;
            }
            if (a.route === "vh") {
                var midYs = [(p1.y + p2.y) / 2 + off];
                for (var vr = 0; vr < rows - 1; vr++) {
                    midYs.push(rowStart[vr] + rowH[vr] + gapY / 2);
                }
                midYs.push(margin + 4);
                midYs.push(height - margin - 4);
                var bestV = null;
                var bestVS = Infinity;
                for (var vmi = 0; vmi < midYs.length; vmi++) {
                    var vy = midYs[vmi];
                    var vp = [p1, { x: p1.x, y: vy }, { x: p2.x, y: vy }, p2];
                    var vs = nodeHits(a.edge, vp) * 1000 + pathLength(vp) * 0.01;
                    if (vs < bestVS) { bestVS = vs; bestV = vp; }
                }
                return bestV;
            }
            return [p1, p2];
        }

        function pathSegments(points) {
            var segs = [];
            for (var si = 1; si < points.length; si++) {
                segs.push([points[si - 1], points[si]]);
            }
            return segs;
        }

        function sharesNode(a, b) {
            return a.from === b.from || a.from === b.to || a.to === b.from || a.to === b.to;
        }

        function nodeHits(edge, points) {
            var hits = 0;
            var segs = pathSegments(points);
            for (var ni = 0; ni < nodeRects.length; ni++) {
                var node = nodeRects[ni];
                if (node.id === edge.from || node.id === edge.to) continue;
                var hit = false;
                for (var si = 0; si < segs.length; si++) {
                    if (segmentIntersectsRect(segs[si][0], segs[si][1], node, 1.5)) {
                        hit = true;
                        break;
                    }
                }
                if (hit) hits += 1;
            }
            return hits;
        }

        function crossingCount(edge, points, paths) {
            var count = 0;
            var segs = pathSegments(points);
            for (var oid in paths) {
                if (oid === edge.id) continue;
                var other = null;
                for (var k = 0; k < validEdges.length; k++) {
                    if (validEdges[k].id === oid) { other = validEdges[k]; break; }
                }
                if (!other || sharesNode(edge, other)) continue;
                if ((pairKeyOf[edge.id] || "") === (pairKeyOf[other.id] || "")) continue;
                var osegs = pathSegments(paths[oid]);
                var crossed = false;
                for (var a = 0; a < segs.length && !crossed; a++) {
                    for (var b = 0; b < osegs.length; b++) {
                        if (segmentsCross(segs[a][0], segs[a][1], osegs[b][0], osegs[b][1])) {
                            crossed = true;
                            break;
                        }
                    }
                }
                if (crossed) count += 1;
            }
            return count;
        }

        function pathLength(points) {
            return polylineLength(points);
        }

        var autoEdges = [];
        for (var ve = 0; ve < validEdges.length; ve++) {
            if (!validEdges[ve].route || validEdges[ve].route === "auto") autoEdges.push(validEdges[ve]);
        }
        var routeScores = {};
        var routeNames = ["straight", "hv", "vh"];
        for (var rn = 0; rn < routeNames.length; rn++) {
            var baseRoute = routeNames[rn];
            var assignment = buildAssignment(baseRoute);
            var ports = buildPorts(assignment);
            var paths = {};
            for (var pa = 0; pa < assignment.length; pa++) {
                paths[assignment[pa].edge.id] = buildPath(assignment[pa], ports);
            }
            for (var ae = 0; ae < autoEdges.length; ae++) {
                var autoEdge = autoEdges[ae];
                if (!routeScores[autoEdge.id]) routeScores[autoEdge.id] = {};
                var pts = paths[autoEdge.id];
                var score = nodeHits(autoEdge, pts) * 1000 +
                    crossingCount(autoEdge, pts, paths) * 60 + pathLength(pts) * 0.01;
                routeScores[autoEdge.id][baseRoute] = score;
            }
        }

        var chosenRoute = {};
        for (var ce = 0; ce < autoEdges.length; ce++) {
            var ceid = autoEdges[ce].id;
            var bestRoute = "auto";
            var bestScore = Infinity;
            for (var rn2 = 0; rn2 < routeNames.length; rn2++) {
                var candidate = routeScores[ceid][routeNames[rn2]];
                if (candidate < bestScore) {
                    bestScore = candidate;
                    bestRoute = routeNames[rn2];
                }
            }
            chosenRoute[ceid] = bestRoute;
        }
        /* 同一对节点上的自动边用同一种路线，保证平行。 */
        for (var pk2 in pairGroups) {
            var pg = pairGroups[pk2];
            var allAuto = true;
            for (var pgi = 0; pgi < pg.length; pgi++) {
                if (pg[pgi].route && pg[pgi].route !== "auto") allAuto = false;
            }
            if (!allAuto || pg.length < 2) continue;
            var bestSum = Infinity;
            var groupRoute = "straight";
            for (var rn3 = 0; rn3 < routeNames.length; rn3++) {
                var sum = 0;
                for (var pgj = 0; pgj < pg.length; pgj++) {
                    sum += routeScores[pg[pgj].id][routeNames[rn3]];
                }
                if (sum < bestSum) {
                    bestSum = sum;
                    groupRoute = routeNames[rn3];
                }
            }
            for (var pgk = 0; pgk < pg.length; pgk++) chosenRoute[pg[pgk].id] = groupRoute;
        }

        var finalAssignment = buildAssignment("straight");
        for (var fa = 0; fa < finalAssignment.length; fa++) {
            var faEdge = finalAssignment[fa].edge;
            if (!faEdge.route || faEdge.route === "auto") {
                finalAssignment[fa].route = chosenRoute[faEdge.id] || "straight";
                var fSides = chooseSides(faEdge, finalAssignment[fa].route);
                finalAssignment[fa].fromSide = fSides.fromSide;
                finalAssignment[fa].toSide = fSides.toSide;
            }
        }
        var finalPorts = buildPorts(finalAssignment);
        var finalPaths = {};
        for (var fp = 0; fp < finalAssignment.length; fp++) {
            finalPaths[finalAssignment[fp].edge.id] = buildPath(finalAssignment[fp], finalPorts);
        }

        /* 折线可能绕到节点行外：先把所有几何平移到可见区域，再放标签。 */
        var minX = Infinity;
        var minY = Infinity;
        var maxX = -Infinity;
        var maxY = -Infinity;
        for (var bni = 0; bni < nodeRects.length; bni++) {
            var bnr = nodeRects[bni];
            minX = Math.min(minX, bnr.x);
            minY = Math.min(minY, bnr.y);
            maxX = Math.max(maxX, bnr.x + bnr.w);
            maxY = Math.max(maxY, bnr.y + bnr.h);
        }
        for (var bpi in finalPaths) {
            var bpts = finalPaths[bpi];
            for (var bpj = 0; bpj < bpts.length; bpj++) {
                minX = Math.min(minX, bpts[bpj].x);
                minY = Math.min(minY, bpts[bpj].y);
                maxX = Math.max(maxX, bpts[bpj].x);
                maxY = Math.max(maxY, bpts[bpj].y);
            }
        }
        var shiftX = minX < margin ? margin - minX : 0;
        var shiftY = minY < margin ? margin - minY : 0;
        if (shiftX || shiftY) {
            for (var sn = 0; sn < nodeRects.length; sn++) {
                var snr = nodeRects[sn];
                snr.x += shiftX;
                snr.y += shiftY;
                snr.labelY += shiftY;
                snr.subY += shiftY;
                snr.slotY += shiftY;
            }
            for (var sp in finalPaths) {
                for (var spi = 0; spi < finalPaths[sp].length; spi++) {
                    finalPaths[sp][spi].x += shiftX;
                    finalPaths[sp][spi].y += shiftY;
                }
            }
            for (var sband = 0; sband < bandLayout.length; sband++) {
                bandLayout[sband].y += shiftY;
            }
            for (var st = 0; st < texts.length; st++) {
                texts[st].x += shiftX;
                texts[st].y += shiftY;
                if (texts[st].blockTop !== undefined) {
                    texts[st].blockTop += shiftY;
                    texts[st].blockBottom += shiftY;
                }
                if (texts[st].boxX !== undefined) {
                    texts[st].boxX += shiftX;
                    texts[st].boxY += shiftY;
                }
            }
            for (var sbl = 0; sbl < nodeBlocks.length; sbl++) {
                nodeBlocks[sbl].x += shiftX;
                nodeBlocks[sbl].y += shiftY;
            }
            width += shiftX;
            height += shiftY;
        }
        maxX += shiftX;
        maxY += shiftY;
        if (maxX > width - margin) width += maxX - (width - margin);
        if (maxY > height - margin) height += maxY - (height - margin);
        for (var bnd = 0; bnd < bandLayout.length; bnd++) {
            bandLayout[bnd].x = margin;
            bandLayout[bnd].w = width - margin * 2;
        }

        var tokenText = {};
        var hasToken = {};
        for (var sti = 0; sti < (spec.steps || []).length; sti++) {
            var tlist = spec.steps[sti].token || [];
            for (var tti = 0; tti < tlist.length; tti++) {
                hasToken[tlist[tti].edge] = true;
                if (tlist[tti].label !== undefined && tlist[tti].label !== null) {
                    var oldW = tokenText[tlist[tti].edge] || "";
                    if (textWidth(String(tlist[tti].label), labelFont, false) >
                        textWidth(oldW, labelFont, false)) {
                        tokenText[tlist[tti].edge] = String(tlist[tti].label);
                    }
                }
            }
        }

        /* token 固定放在边的 60% 处、向一侧偏 8px；标签放置时避开它。
         * prefers-reduced-motion 下不移动，因此位置就是这里算出的点。 */
        var tokenDrafts = {};
        for (var tde = 0; tde < finalAssignment.length; tde++) {
            var tedge = finalAssignment[tde].edge;
            if (!hasToken[tedge.id]) continue;
            var ttext = tokenText[tedge.id] || "";
            var tw = textWidth(ttext, labelFont, false) + 10;
            var tinfo = pointAtTangent(finalPaths[tedge.id], 0.6);
            var tlen = Math.hypot(tinfo.dx, tinfo.dy) || 1;
            var tnx = -tinfo.dy / tlen;
            var tny = tinfo.dx / tlen;
            var chosenToken = null;
            for (var tsgn = 1; tsgn >= -1 && !chosenToken; tsgn -= 2) {
                var ttx = tinfo.x + tnx * 8 * tsgn;
                var tty = tinfo.y + tny * 8 * tsgn;
                var trc = { x: ttx - tw / 2, y: tty - 8, w: tw, h: 16, text: ttext };
                if (trc.x < margin || trc.x + trc.w > width - margin ||
                    trc.y < margin || trc.y + trc.h > height - margin) continue;
                var tbad = false;
                for (var tnode = 0; tnode < nodeRects.length; tnode++) {
                    if (rectsOverlap(trc, nodeRects[tnode])) { tbad = true; break; }
                }
                if (!tbad) chosenToken = trc;
            }
            if (!chosenToken) {
                chosenToken = {
                    x: clamp(tinfo.x + tnx * 8, margin + tw / 2 + 1, width - margin - tw / 2 - 1),
                    y: clamp(tinfo.y + tny * 8, margin + 9, height - margin - 9),
                    w: tw, h: 16, text: ttext
                };
            }
            tokenDrafts[tedge.id] = chosenToken;
        }

        var placedLabels = [];
        var pathsById = finalPaths;
        for (var fe = 0; fe < finalAssignment.length; fe++) {
            var fa2 = finalAssignment[fe];
            var edge = fa2.edge;
            var points = finalPaths[edge.id];
            var labelText = edge.label || "";
            var labelLines = splitLines(labelText);
            var labelW = labelText ? maxLineWidth(labelText, labelFont, false) + 10 : 0;
            var labelH = labelText ? Math.max(17, labelLines.length * 14 + 3) : 0;
            var label = {
                x: 0, y: 0, w: labelW, h: labelH, text: labelText,
                cx: 0, cy: 0, error: false
            };
            if (labelText) {
                var fractions = [0.5, 0.42, 0.58, 0.35, 0.65, 0.28, 0.72, 0.22, 0.78, 0.16, 0.84];
                var placed = null;
                for (var fi = 0; fi < fractions.length && !placed; fi++) {
                    var pt = pointAt(points, fractions[fi]);
                    var variants = [
                        { x: pt.x - labelW / 2, y: pt.y - labelH / 2 },
                        { x: pt.x - labelW / 2, y: pt.y - labelH - 4 },
                        { x: pt.x - labelW / 2, y: pt.y + 4 },
                        { x: pt.x - labelW - 10, y: pt.y - labelH / 2 },
                        { x: pt.x + 10, y: pt.y - labelH / 2 }
                    ];
                    for (var vi = 0; vi < variants.length && !placed; vi++) {
                        var lr = {
                            x: clamp(variants[vi].x, margin + 2, width - margin - labelW - 2),
                            y: clamp(variants[vi].y, margin + 2, height - margin - labelH - 2),
                            w: labelW, h: labelH, text: labelText,
                            cx: 0, cy: 0
                        };
                        lr.cx = lr.x + labelW / 2;
                        lr.cy = lr.y + labelH / 2;
                        var bad = false;
                        for (var ln = 0; ln < nodeRects.length; ln++) {
                            if (rectsOverlap(lr, nodeRects[ln])) { bad = true; break; }
                        }
                        if (!bad) {
                            for (var pl = 0; pl < placedLabels.length; pl++) {
                                if (rectsOverlap(lr, placedLabels[pl])) { bad = true; break; }
                            }
                        }
                        if (!bad) {
                            for (var td in tokenDrafts) {
                                if (rectsOverlap(lr, tokenDrafts[td])) { bad = true; break; }
                            }
                        }
                        if (!bad) {
                            for (var pe in pathsById) {
                                if (pe === edge.id) continue;
                                var psegs = pathSegments(pathsById[pe]);
                                for (var ps = 0; ps < psegs.length; ps++) {
                                    if (segmentIntersectsRect(psegs[ps][0], psegs[ps][1], lr, 0)) {
                                        bad = true;
                                        break;
                                    }
                                }
                                if (bad) break;
                            }
                        }
                        if (!bad) {
                            placed = lr;
                            break;
                        }
                    }
                }
                if (!placed) {
                    var mid = pointAt(points, 0.5);
                    placed = {
                        x: clamp(mid.x - labelW / 2, margin + 2, width - margin - labelW - 2),
                        y: clamp(mid.y - labelH / 2, margin + 2, height - margin - labelH - 2),
                        w: labelW, h: labelH, text: labelText, cx: 0, cy: 0
                    };
                    placed.cx = placed.x + labelW / 2;
                    placed.cy = placed.y + labelH / 2;
                    placed.error = true;
                }
                label = placed;
                placedLabels.push(placed);
            }

            var tokenBest = tokenDrafts[edge.id] ||
                { x: 0, y: 0, w: 0, h: 0, text: "" };
            if (tokenBest.text) {
                addText(texts, tokenBest.text, tokenBest.x, tokenBest.y, labelFont,
                    Math.max(10, tokenBest.w - 8), false, "middle");
            }
            var recEdge = {
                id: edge.id, from: edge.from, to: edge.to, points: points,
                route: fa2.route, fromSide: fa2.fromSide, toSide: fa2.toSide,
                dashed: !!edge.dashed, arrow: edge.arrow || "end",
                hidden: !!edge.hidden, label: label, token: tokenBest,
                parallelIndex: parallelIndex[edge.id] || 0,
                parallelCount: parallelCount[edge.id] || 1,
                font: labelFont
            };
            edgesById[edge.id] = recEdge;
            edgeLayout.push(recEdge);
            if (labelText) {
                for (var lli = 0; lli < labelLines.length; lli++) {
                    addText(texts, labelLines[lli], label.cx,
                        label.cy + (lli - (labelLines.length - 1) / 2) * 14,
                        labelFont, Math.max(10, labelW - 8), false, "middle",
                        { blockId: "flow:" + edge.id + ":label", box: label });
                }
            }
        }

        return {
            kind: "flow", width: width, height: height, margin: margin,
            cols: cols, rows: rows, gapX: gapX, gapY: gapY,
            colW: colW, rowH: rowH, colStart: colStart, rowStart: rowStart,
            nodes: nodeRects, nodesById: nodesById, edges: edgeLayout, edgesById: edgesById,
            bands: bandLayout, bandW: bandW, font: font, subFont: subFont,
            labelFont: labelFont, bandFont: bandFont, slotFont: slotFont,
            nodeBlocks: nodeBlocks, texts: texts
        };
    }

    /* ------------------------------------------------------------------ *
     * chart
     * ------------------------------------------------------------------ */

    function niceStep(range, target) {
        var raw = range / Math.max(1, target);
        var power = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
        var base = raw / power;
        var step;
        if (base <= 1) step = 1;
        else if (base <= 2) step = 2;
        else if (base <= 5) step = 5;
        else step = 10;
        return step * power;
    }

    function wrapChartLabel(text, maxWidth, fontSize, maxLines) {
        var chars = String(text).split("");
        var lines = [];
        var current = "";
        for (var i = 0; i < chars.length; i++) {
            var candidate = current + chars[i];
            if (current === "" || textWidth(candidate, fontSize, false) <= maxWidth) {
                current = candidate;
            } else if (lines.length < maxLines - 1) {
                lines.push(current);
                current = chars[i];
            } else {
                current = candidate;
            }
        }
        if (current !== "" || !lines.length) lines.push(current);
        return lines;
    }

    function niceXTicks(min, max, logScale) {
        if (logScale) {
            var lo = Math.floor(Math.log2(min));
            var hi = Math.ceil(Math.log2(max));
            var powers = [];
            for (var p = lo; p <= hi; p++) powers.push(Math.pow(2, p));
            if (powers.length > 10) {
                var stride = Math.ceil(powers.length / 10);
                var kept = [];
                for (var k = 0; k < powers.length; k += stride) kept.push(powers[k]);
                if (kept.length > 10) kept = kept.slice(0, 10);
                if (kept.length && kept[kept.length - 1] !== powers[powers.length - 1]) {
                    if (kept.length < 10) kept.push(powers[powers.length - 1]);
                    else kept[kept.length - 1] = powers[powers.length - 1];
                }
                powers = kept;
            }
            return powers;
        }
        var step = niceStep(max - min || 1, 6);
        var start = Math.ceil(min / step - 1e-9) * step;
        var out = [];
        for (var value = start; value <= max + step * 1e-9; value += step) {
            out.push(Math.round(value * 1e9) / 1e9);
        }
        if (!out.length) out = [min, max];
        return out;
    }

    function boxesOverlap(a, b) {
        return a.x < b.x + b.w && b.x < a.x + a.w &&
            a.y < b.y + b.h && b.y < a.y + a.h;
    }

    function layoutChart(spec) {
        var rows = spec.rows || [];
        var width = 640;
        var height = 320;
        var texts = [];
        var columns = rows.length ? Object.keys(rows[0]) : [];
        var xKey = columns[0] || "";
        var series = columns.slice(1);
        var type = spec.type === "bar" ? "bar" : "line";
        var xScale = spec.x && spec.x.scale === "log2" ? "log2" : "linear";
        var left = 58;
        var top = series.length > 1 ? 42 : 26;
        var bottom = 58;
        var right = 24;
        var maxEndLabel = 0;
        if (type === "line" && series.length > 1 && series.length <= 4) {
            for (var e = 0; e < series.length; e++) {
                maxEndLabel = Math.max(maxEndLabel, textWidth(series[e], 11, false) + 12);
            }
            right = Math.max(right, maxEndLabel);
        }
        var plotW = width - left - right;
        var plotH = height - top - bottom;
        var xValues = [];
        var i;
        for (i = 0; i < rows.length; i++) {
            xValues.push(type === "line" ? Number(rows[i][xKey]) : String(rows[i][xKey]));
        }
        var xMin = 0;
        var xMax = 1;
        var singleX = false;
        if (type === "line") {
            var nums = xValues.filter(function (v) { return Number.isFinite(v); });
            xMin = nums.length ? Math.min.apply(null, nums) : 0;
            xMax = nums.length ? Math.max.apply(null, nums) : 1;
            singleX = Math.abs(xMax - xMin) < 1e-12;
        }
        var logScale = xScale === "log2" && type === "line" && xMin > 0;
        var tx = function (value) { return logScale ? Math.log2(value) : value; };
        var txMin = tx(xMin);
        var txMax = tx(xMax);
        var yMin = spec.y && typeof spec.y.min === "number" ? spec.y.min : 0;
        var dataMax = -Infinity;
        for (i = 0; i < rows.length; i++) {
            for (var s = 0; s < series.length; s++) {
                var value = Number(rows[i][series[s]]);
                if (Number.isFinite(value)) dataMax = Math.max(dataMax, value);
            }
        }
        if (!Number.isFinite(dataMax)) dataMax = 1;
        var step = niceStep(dataMax - yMin || 1, 4);
        var yMax = Math.ceil((dataMax - yMin) / step) * step + yMin;
        if (yMax <= yMin) yMax = yMin + step;
        var ticks = [];
        for (var tv = yMin; tv <= yMax + step * 0.001; tv += step) ticks.push(tv);

        var xPosValue = function (value) {
            if (singleX || txMin === txMax) return left + plotW / 2;
            return left + (tx(value) - txMin) / (txMax - txMin) * plotW;
        };
        var xPos = function (index) {
            if (type === "bar") return left + (index + 0.5) * (plotW / Math.max(1, rows.length));
            return xPosValue(Number(xValues[index]));
        };
        var yPos = function (value) {
            return top + plotH - (value - yMin) / (yMax - yMin) * plotH;
        };

        for (i = 0; i < ticks.length; i++) {
            addText(texts, String(Math.round(ticks[i] * 1000) / 1000), left - 8, yPos(ticks[i]),
                11, left - 14, false, "end");
        }
        if (spec.x && spec.x.label) {
            addText(texts, spec.x.label, left + plotW / 2, height - 10, 12, plotW, false, "middle");
        }
        if (spec.y && spec.y.label) {
            var yLabel = spec.y.label + (spec.y.unit ? "（" + spec.y.unit + "）" : "");
            addText(texts, yLabel, 16, top + plotH / 2, 12, plotH, false, "middle");
            texts[texts.length - 1].rotated = true;
        }

        var legend = [];
        if (series.length > 1) {
            var lx = left;
            for (i = 0; i < series.length; i++) {
                var lw = textWidth(series[i], 11, false);
                legend.push({ label: series[i], index: i, x: lx, y: 16, w: lw + 18 });
                addText(texts, series[i], lx + 14, 22, 11, lw + 2, false, "start");
                lx += lw + 34;
            }
        }

        var bars = [];
        if (type === "bar") {
            var slot = plotW / Math.max(1, rows.length);
            var groupW = slot * 0.72;
            var gap = 2;
            var barW = (groupW - gap * (series.length - 1)) / Math.max(1, series.length);
            for (i = 0; i < rows.length; i++) {
                for (s = 0; s < series.length; s++) {
                    var v = Number(rows[i][series[s]]);
                    var yTop = yPos(v);
                    bars.push({
                        x: left + i * slot + (slot - groupW) / 2 + s * (barW + gap),
                        y: yTop, w: barW, h: top + plotH - yTop,
                        index: i, series: s, value: v
                    });
                }
            }
        }

        var points = [];
        if (type === "line") {
            for (i = 0; i < rows.length; i++) {
                for (s = 0; s < series.length; s++) {
                    var val = Number(rows[i][series[s]]);
                    points.push({ x: xPos(i), y: yPos(val), index: i, series: s, value: val });
                }
            }
        }

        var endLabels = [];
        if (type === "line" && series.length > 1 && series.length <= 4) {
            var endFont = 11;
            var endLineH = endFont * 1.22;
            var endCandidates = [];
            for (s = 0; s < series.length; s++) {
                var last = points[(rows.length - 1) * series.length + s];
                if (!last) continue;
                endCandidates.push({
                    text: series[s], x: last.x + 8, y: last.y, index: s,
                    maxWidth: right - 10,
                    w: textWidth(series[s], endFont, false), h: endLineH
                });
            }
            /* 从上往下放；重合时先往下挪一行，再往上挪一行，都不行就不画。
             * 图例不依赖这里，所以省掉末端标签不会丢信息。 */
            endCandidates.sort(function (a, b) {
                return a.y - b.y || a.index - b.index;
            });
            var placedEndBoxes = [];
            for (var ec = 0; ec < endCandidates.length; ec++) {
                var cand = endCandidates[ec];
                var endOffsets = [0, endLineH, -endLineH];
                var chosenY = null;
                for (var eo = 0; eo < endOffsets.length; eo++) {
                    var box = { x: cand.x, y: cand.y + endOffsets[eo] - cand.h / 2,
                                w: cand.w, h: cand.h };
                    if (box.y < 2 || box.y + box.h > height - 2) continue;
                    var clash = false;
                    for (var pb = 0; pb < placedEndBoxes.length; pb++) {
                        if (boxesOverlap(box, placedEndBoxes[pb])) {
                            clash = true;
                            break;
                        }
                    }
                    if (!clash) {
                        chosenY = box.y + box.h / 2;
                        placedEndBoxes.push(box);
                        break;
                    }
                }
                if (chosenY === null) continue;
                endLabels.push({
                    text: cand.text, x: cand.x, y: chosenY, index: cand.index,
                    maxWidth: cand.maxWidth, w: cand.w, h: cand.h
                });
            }
            endLabels.sort(function (a, b) { return a.index - b.index; });
            for (var el = 0; el < endLabels.length; el++) {
                addText(texts, endLabels[el].text, endLabels[el].x, endLabels[el].y,
                    endFont, endLabels[el].maxWidth, false, "start");
            }
        }

        /* x 轴刻度：折线图标数据里出现的 x 值（>10 个时取整齐刻度），
         * 柱状图每根柱子下面标类别，最多两行。 */
        var tickY = top + plotH + 15;
        var xTicks = [];
        if (type === "line") {
            var uniqueX = [];
            for (i = 0; i < xValues.length; i++) {
                var seen = false;
                for (var u = 0; u < uniqueX.length; u++) {
                    if (uniqueX[u] === xValues[i]) { seen = true; break; }
                }
                if (!seen) uniqueX.push(xValues[i]);
            }
            var tickValues = uniqueX.length <= 10 ? uniqueX :
                niceXTicks(xMin, xMax, logScale);
            var positions = tickValues.map(xPosValue);
            for (i = 0; i < tickValues.length; i++) {
                var gapW = plotW;
                if (i > 0) gapW = Math.min(gapW, positions[i] - positions[i - 1]);
                if (i < positions.length - 1) gapW = Math.min(gapW, positions[i + 1] - positions[i]);
                var maxW = Math.max(20, gapW - 4);
                var label = niceLabel(tickValues[i]);
                xTicks.push({
                    x: positions[i], y: tickY, lines: [label],
                    maxWidth: maxW, font: 10, value: tickValues[i]
                });
                addText(texts, label, positions[i], tickY, 10, maxW, false, "middle");
            }
        } else {
            var barSlot = plotW / Math.max(1, rows.length);
            for (i = 0; i < rows.length; i++) {
                var catWidth = Math.max(20, barSlot - 8);
                var lines = wrapChartLabel(String(xValues[i]), catWidth, 10, 2);
                var cx = left + (i + 0.5) * barSlot;
                xTicks.push({
                    x: cx, y: tickY, lines: lines, maxWidth: catWidth, font: 10, index: i
                });
                for (var li = 0; li < lines.length; li++) {
                    addText(texts, lines[li], cx, tickY + li * 12, 10, catWidth, false, "middle");
                }
            }
        }

        /* 单系列柱状图在柱顶写数值；多系列靠悬停和图例。 */
        var valueLabels = [];
        if (type === "bar" && series.length === 1) {
            for (i = 0; i < bars.length; i++) {
                var bar = bars[i];
                var valueText = niceLabel(bar.value);
                var valueY = Math.max(8, bar.y - 8);
                var valueW = Math.max(16, bar.w - 4);
                valueLabels.push({ x: bar.x + bar.w / 2, y: valueY, text: valueText, maxWidth: valueW });
                addText(texts, valueText, bar.x + bar.w / 2, valueY, 10, valueW, false, "middle");
            }
        }

        return {
            kind: "chart", width: width, height: height, type: type,
            left: left, top: top, plotW: plotW, plotH: plotH, bottom: bottom, right: right,
            rows: rows, xKey: xKey, series: series, xValues: xValues, xMin: xMin, xMax: xMax,
            xScale: xScale, logScale: logScale, xTicks: xTicks, valueLabels: valueLabels,
            yMin: yMin, yMax: yMax, ticks: ticks, step: step,
            xPos: xPos, yPos: yPos, points: points, bars: bars,
            legend: legend, endLabels: endLabels, note: spec.note || "", texts: texts
        };
    }

    /* ------------------------------------------------------------------ *
     * net：按坐标摆放的矩阵、神经元、层和箭头
     * ------------------------------------------------------------------ */

    function netNum(value, fallback) {
        return typeof value === "number" && isFinite(value) ? value : fallback;
    }

    function netPoint(value, ox, oy) {
        return {
            x: (Array.isArray(value) ? netNum(value[0], 0) : 0) + (ox || 0),
            y: (Array.isArray(value) ? netNum(value[1], 0) : 0) + (oy || 0)
        };
    }

    function netPaint(item, fallback) {
        if (item && item.tone) return " ccfig-tone-" + item.tone;
        var index = item && item.color ? item.color : fallback;
        return index ? " " + colorClass((index - 1) % 8) : "";
    }

    function netTextBox(t) {
        var width = textWidth(t.text, t.fontSize, !!t.mono);
        var x1 = t.anchor === "end" ? t.x - width :
            (t.anchor === "start" ? t.x : t.x - width / 2);
        return { x: x1, y: t.y - t.fontSize * 0.6, w: width, h: t.fontSize * 1.2 };
    }

    function netAddText(list, text, x, y, fontSize, maxWidth, opts) {
        opts = opts || {};
        var lines = splitLines(text);
        var lineHeight = fontSize * 1.22;
        var blockH = lines.length * lineHeight;
        for (var i = 0; i < lines.length; i++) {
            if (lines[i] === "") continue;
            var item = {
                text: lines[i],
                x: x,
                y: y + (i - (lines.length - 1) / 2) * lineHeight,
                fontSize: fontSize,
                maxWidth: maxWidth === undefined ? 10000 : maxWidth,
                mono: !!opts.mono,
                anchor: opts.anchor || "middle",
                math: !!opts.math,
                weight: opts.weight || "",
                cls: opts.cls || "",
                cellText: !!opts.cellText,
                onFill: !!opts.onFill,
                blockH: blockH,
                blockTop: y - blockH / 2,
                blockBottom: y + blockH / 2
            };
            item.bbox = netTextBox(item);
            list.push(item);
        }
    }

    function netUnion(boxes) {
        var x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
        for (var i = 0; i < boxes.length; i++) {
            var b = boxes[i];
            if (!b) continue;
            x1 = Math.min(x1, b.x);
            y1 = Math.min(y1, b.y);
            x2 = Math.max(x2, b.x + b.w);
            y2 = Math.max(y2, b.y + b.h);
        }
        if (!isFinite(x1)) return { x: 0, y: 0, w: 0, h: 0 };
        return { x: x1, y: y1, w: x2 - x1, h: y2 - y1 };
    }

    function netTextUnion(texts) {
        var boxes = [];
        for (var i = 0; i < texts.length; i++) boxes.push(texts[i].bbox);
        return boxes;
    }

    function netRuns(values) {
        var arr = (values || []).slice().sort(function (a, b) { return a - b; });
        var runs = [];
        for (var i = 0; i < arr.length; i++) {
            var v = Math.trunc(arr[i]);
            if (runs.length && v === runs[runs.length - 1].end + 1) {
                runs[runs.length - 1].end = v;
            } else {
                runs.push({ start: v, end: v });
            }
        }
        return runs;
    }

    function netIndexSet(values) {
        var out = {};
        for (var i = 0; i < (values || []).length; i++) out[Math.trunc(values[i])] = true;
        return out;
    }

    function netMasked(mask, r, c) {
        if (!mask) return false;
        if (mask === "upper") return c > r;
        if (mask === "lower") return c < r;
        if (Array.isArray(mask)) return !!(mask[r] && mask[r][c]);
        return false;
    }

    function layoutNetMatrix(item, ox, oy) {
        var x = netNum(item.at && item.at[0], 0) + ox;
        var y = netNum(item.at && item.at[1], 0) + oy;
        var rows = netNum(item.rows, 1);
        var cols = netNum(item.cols, 1);
        var cell = netNum(item.cell, 16);
        var cw = netNum(item.cellW, cell);
        var ch = netNum(item.cellH, cell);
        var w = cols * cw;
        var h = rows * ch;
        var grid = item.grid !== false;
        var texts = [];
        var boxes = [{ x: x, y: y, w: w, h: h }];
        var rowSkip = netIndexSet(item.skipRows);
        var colSkip = netIndexSet(item.skipCols);
        var paint = netPaint(item, 1);

        var colLabels = item.colLabels || [];
        var hasColLabels = colLabels.length > 0;
        for (var c0 = 0; c0 < colLabels.length; c0++) {
            if (colLabels[c0] === null || colLabels[c0] === undefined || String(colLabels[c0]) === "") continue;
            netAddText(texts, String(colLabels[c0]), x + c0 * cw + cw / 2, y - 7, 10, 10000,
                { cls: "ccfig-net-label" });
        }
        var rowLabels = item.rowLabels || [];
        for (var r0 = 0; r0 < rowLabels.length; r0++) {
            if (rowLabels[r0] === null || rowLabels[r0] === undefined || String(rowLabels[r0]) === "") continue;
            netAddText(texts, String(rowLabels[r0]), x - 6, y + r0 * ch + ch / 2, 10, 10000,
                { cls: "ccfig-net-label", anchor: "end" });
        }
        if (item.label !== undefined && item.label !== null && String(item.label) !== "") {
            var labelSize = 12;
            var labelLines = splitLines(String(item.label)).length;
            var labelY = y - (hasColLabels ? 22 : 9) - (labelLines - 1) * labelSize * 1.22 / 2;
            netAddText(texts, String(item.label), x + w / 2, labelY, labelSize, 10000,
                { cls: "ccfig-net-label ccfig-net-title" });
        }
        if (item.sub !== undefined && item.sub !== null && String(item.sub) !== "") {
            netAddText(texts, String(item.sub), x + w / 2, y + h + 12, 10, 10000,
                { cls: "ccfig-net-label ccfig-net-sub" });
        }

        var cells = [];
        if (grid) {
            var textGrid = item.text || [];
            var values = item.values || [];
            var scale = item.scale === "div" ? "div" : "seq";
            var negColor = netNum(item.negColor, 2);
            for (var r = 0; r < rows; r++) {
                for (var c = 0; c < cols; c++) {
                    if (rowSkip[r] || colSkip[c]) {
                        cells.push(null);
                        continue;
                    }
                    var value = values[r] ? values[r][c] : null;
                    var cellText = textGrid[r] ? textGrid[r][c] : null;
                    var masked = netMasked(item.mask, r, c);
                    var one = {
                        r: r, c: c, x: x + c * cw, y: y + r * ch, w: cw, h: ch,
                        value: value, text: cellText, masked: masked,
                        fillClass: "ccfig-net-cell", textSize: 0, onFill: false
                    };
                    if (value !== null && value !== undefined && typeof value === "number") {
                        var negative = scale === "div" && value < 0;
                        one.fillClass += " ccfig-net-fill" +
                            (negative ? " " + colorClass((negColor - 1) % 8) : paint);
                        one.fillOpacity = scale === "div" ? Math.abs(value) : value;
                        one.onFill = one.fillOpacity > 0.55;
                        /* 很浅的格子用底色描边会看不见边框，仍用格线色 */
                        if (one.fillOpacity < 0.2) one.fillClass += " ccfig-net-faint";
                    }
                    if (cellText !== null && cellText !== undefined && String(cellText) !== "" &&
                            !masked) {
                        var units = Math.max(0.1, textWidth(String(cellText), 1, false));
                        one.textSize = Math.max(5, Math.min(14, ch * 0.7, cw * 0.9 / units));
                        netAddText(texts, String(cellText),
                            one.x + cw / 2, one.y + ch / 2, one.textSize, cw,
                            { cls: "ccfig-net-cell-text", cellText: true, onFill: one.onFill });
                    }
                    cells.push(one);
                }
            }
        } else if (item.inner !== undefined && item.inner !== null && String(item.inner) !== "") {
            var innerSize = Math.min(16, Math.max(9, ch * 0.8));
            netAddText(texts, String(item.inner), x + w / 2, y + h / 2, innerSize, 10000,
                { cls: "ccfig-net-label ccfig-net-inner" });
        }

        var rowRuns = netRuns(item.skipRows);
        var colRuns = netRuns(item.skipCols);
        var ellSize = Math.min(13, Math.max(9, Math.min(cw * 1.1, ch * 0.8)));
        var midRow = Math.floor(rows / 2);
        var midCol = Math.floor(cols / 2);
        function netRunSlots(run, cell) {
            var count = (run.end - run.start + 1) * cell;
            var n = Math.min(3, Math.max(1, Math.floor(count / 24)));
            var slots = [];
            for (var k = 1; k <= n; k++) {
                slots.push(run.start + (run.end - run.start + 1) * k / (n + 1));
            }
            return slots;
        }
        for (var rr = 0; rr < rowRuns.length; rr++) {
            if (colSkip[midCol]) continue;
            var rowSlots = netRunSlots(rowRuns[rr], ch);
            for (var rs = 0; rs < rowSlots.length; rs++) {
                netAddText(texts, "⋮", x + w / 2, y + rowSlots[rs] * ch, ellSize, 10000,
                    { cls: "ccfig-net-label ccfig-net-skip" });
            }
        }
        for (var cc = 0; cc < colRuns.length; cc++) {
            if (rowSkip[midRow]) continue;
            var colSlots = netRunSlots(colRuns[cc], cw);
            for (var cs = 0; cs < colSlots.length; cs++) {
                netAddText(texts, "⋯", x + colSlots[cs] * cw, y + h / 2, ellSize, 10000,
                    { cls: "ccfig-net-label ccfig-net-skip" });
            }
        }
        for (var ri = 0; ri < rowRuns.length; ri++) {
            for (var ci = 0; ci < colRuns.length; ci++) {
                netAddText(texts, "⋱",
                    x + (colRuns[ci].start + colRuns[ci].end + 1) * cw / 2,
                    y + (rowRuns[ri].start + rowRuns[ri].end + 1) * ch / 2,
                    ellSize, 10000,
                    { cls: "ccfig-net-label ccfig-net-skip" });
            }
        }

        for (var ti = 0; ti < texts.length; ti++) boxes.push(texts[ti].bbox);
        return {
            type: "matrix", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone,
            x: x, y: y, w: w, h: h, rows: rows, cols: cols, cw: cw, ch: ch,
            grid: grid, cells: cells, rowSkip: rowSkip, colSkip: colSkip,
            fillOpacity: netNum(item.fillOpacity, 0.2), paint: paint,
            highlight: item.highlight || null, mask: item.mask || null,
            texts: texts, box: netUnion(boxes),
            core: { shape: "rect", x: x, y: y, w: w, h: h, cx: x + w / 2, cy: y + h / 2 }
        };
    }

    function layoutNetNeurons(item, ox, oy) {
        var at = netPoint(item.at, ox, oy);
        var n = netNum(item.n, 1);
        var r = netNum(item.r, 9);
        var dir = item.dir === "h" ? "h" : "v";
        var gap = netNum(item.gap, 2.6 * r);
        var skip = item.skip === undefined ? -1 : Math.trunc(item.skip);
        var values = item.values || [];
        var scale = item.scale === "div" ? "div" : "seq";
        var negColor = netNum(item.negColor, 2);
        var paint = netPaint(item, 1);
        var centers = [];
        var gapPoint = null;
        for (var i = 0; i < n; i++) {
            var slot = (skip >= 0 && i >= skip) ? i + 1 : i;
            var cx = dir === "h" ? at.x + slot * gap : at.x;
            var cy = dir === "v" ? at.y + slot * gap : at.y;
            centers.push({ x: cx, y: cy, value: values[i] });
        }
        if (skip >= 0) {
            gapPoint = dir === "h" ? { x: at.x + skip * gap, y: at.y } :
                { x: at.x, y: at.y + skip * gap };
        }
        var texts = [];
        var boxes = [];
        for (var ci = 0; ci < centers.length; ci++) {
            boxes.push({
                x: centers[ci].x - r, y: centers[ci].y - r, w: r * 2, h: r * 2
            });
        }
        var labelLines = splitLines(item.label || "").length;
        if (item.label !== undefined && item.label !== null && String(item.label) !== "") {
            if (dir === "v") {
                var ly = centers.length ? at.y - r - 9 - (labelLines - 1) * 12 * 1.22 / 2 : at.y;
                netAddText(texts, String(item.label), at.x, ly, 12, 10000,
                    { cls: "ccfig-net-label ccfig-net-title" });
            } else {
                netAddText(texts, String(item.label), at.x - r - 9, at.y, 12, 10000,
                    { cls: "ccfig-net-label ccfig-net-title", anchor: "end" });
            }
        }
        var subLines = splitLines(item.sub || "").length;
        if (item.sub !== undefined && item.sub !== null && String(item.sub) !== "") {
            var last = centers.length ? centers[centers.length - 1] : { x: at.x, y: at.y };
            if (dir === "v") {
                netAddText(texts, String(item.sub), at.x,
                    last.y + r + 9 + (subLines - 1) * 10 * 1.22 / 2, 10, 10000,
                    { cls: "ccfig-net-label ccfig-net-sub" });
            } else {
                netAddText(texts, String(item.sub), last.x + r + 9, at.y, 10, 10000,
                    { cls: "ccfig-net-label ccfig-net-sub", anchor: "start" });
            }
        }
        if (gapPoint) {
            netAddText(texts, dir === "v" ? "⋮" : "⋯", gapPoint.x, gapPoint.y, 12, 10000,
                { cls: "ccfig-net-label ccfig-net-skip" });
        }
        for (var ti = 0; ti < texts.length; ti++) boxes.push(texts[ti].bbox);
        var x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
        for (var bi = 0; bi < centers.length; bi++) {
            x1 = Math.min(x1, centers[bi].x - r);
            y1 = Math.min(y1, centers[bi].y - r);
            x2 = Math.max(x2, centers[bi].x + r);
            y2 = Math.max(y2, centers[bi].y + r);
        }
        if (!isFinite(x1)) {
            x1 = at.x; y1 = at.y; x2 = at.x; y2 = at.y;
        }
        return {
            type: "neurons", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone,
            centers: centers, r: r, dir: dir, gap: gap, skip: skip,
            scale: scale, negColor: negColor, paint: paint,
            hasValues: values.length > 0, texts: texts, box: netUnion(boxes),
            core: {
                shape: "rect", x: x1, y: y1, w: x2 - x1, h: y2 - y1,
                cx: (x1 + x2) / 2, cy: (y1 + y2) / 2
            }
        };
    }

    function layoutNetBox(item, ox, oy) {
        var x = netNum(item.at && item.at[0], 0) + ox;
        var y = netNum(item.at && item.at[1], 0) + oy;
        var w = netNum(item.w, 80);
        var h = netNum(item.h, 40);
        var label = item.label === undefined || item.label === null ? "" : String(item.label);
        var sub = item.sub === undefined || item.sub === null ? "" : String(item.sub);
        var labelLines = splitLines(label).length;
        var labelFont = 13;
        var subFont = 10;
        var labelH = labelLines * labelFont * 1.22;
        var subH = sub ? subFont * 1.22 : 0;
        var contentH = labelH + (sub ? 4 + subH : 0);
        var top = y + (h - contentH) / 2;
        var texts = [];
        if (label) {
            netAddText(texts, label, x + w / 2, top + labelH / 2, labelFont, w - 8,
                { cls: "ccfig-net-box-label" });
        }
        if (sub) {
            netAddText(texts, sub, x + w / 2, top + labelH + 4 + subH / 2, subFont, w - 8,
                { cls: "ccfig-net-box-sub" });
        }
        var boxes = [{ x: x, y: y, w: w, h: h }].concat(netTextUnion(texts));
        return {
            type: "box", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone,
            x: x, y: y, w: w, h: h, shape: item.shape || "rect",
            dashed: !!item.dashed, paint: netPaint(item, 1),
            texts: texts, box: netUnion(boxes),
            core: { shape: "rect", x: x, y: y, w: w, h: h, cx: x + w / 2, cy: y + h / 2 }
        };
    }

    function layoutNetOp(item, ox, oy) {
        var at = netPoint(item.at, ox, oy);
        var r = netNum(item.r, 11);
        var sym = item.sym === undefined ? "" : String(item.sym);
        var units = Math.max(0.1, textWidth(sym, 1, false));
        var size = Math.max(7, Math.min(16, r * 1.7 / units));
        var texts = [];
        netAddText(texts, sym, at.x, at.y, size, r * 1.9, { cls: "ccfig-net-op-text" });
        var boxes = [{
            x: at.x - r, y: at.y - r, w: r * 2, h: r * 2
        }].concat(netTextUnion(texts));
        return {
            type: "op", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone,
            cx: at.x, cy: at.y, r: r, paint: netPaint(item, 1),
            texts: texts, box: netUnion(boxes),
            core: { shape: "circle", cx: at.x, cy: at.y, r: r }
        };
    }

    function layoutNetText(item, ox, oy) {
        var at = netPoint(item.at, ox, oy);
        var size = netNum(item.size, 13);
        var texts = [];
        netAddText(texts, String(item.text === undefined || item.text === null ? "" : item.text),
            at.x, at.y, size, 10000, {
                anchor: item.anchor || "middle",
                weight: item.weight === "bold" ? "bold" : "",
                math: !!item.math,
                cls: "ccfig-net-text"
            });
        var paint = netPaint(item, null);
        for (var pi = 0; pi < texts.length; pi++) texts[pi].paint = paint;
        var boxes = netTextUnion(texts);
        var u = netUnion(boxes);
        return {
            type: "text", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone, paint: paint,
            texts: texts, box: u,
            core: { shape: "rect", x: u.x, y: u.y, w: u.w, h: u.h, cx: at.x, cy: at.y }
        };
    }

    function layoutNetGroup(item, ox, oy) {
        var x = netNum(item.at && item.at[0], 0) + ox;
        var y = netNum(item.at && item.at[1], 0) + oy;
        var w = netNum(item.w, 100);
        var h = netNum(item.h, 80);
        var texts = [];
        if (item.label !== undefined && item.label !== null && String(item.label) !== "") {
            netAddText(texts, String(item.label), x + 10, y + 15, 12, 10000,
                { cls: "ccfig-net-group-label", anchor: "start" });
        }
        if (item.note !== undefined && item.note !== null && String(item.note) !== "") {
            netAddText(texts, String(item.note), x + w + 8, y + h / 2, 14, 10000,
                { cls: "ccfig-net-group-note", anchor: "start" });
        }
        var boxes = [{ x: x, y: y, w: w, h: h }].concat(netTextUnion(texts));
        return {
            type: "group", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone, paint: netPaint(item, null),
            x: x, y: y, w: w, h: h, texts: texts, box: netUnion(boxes),
            core: { shape: "rect", x: x, y: y, w: w, h: h, cx: x + w / 2, cy: y + h / 2 }
        };
    }

    function layoutNetBrace(item, ox, oy) {
        var a = netPoint(item.from, ox, oy);
        var b = netPoint(item.to, ox, oy);
        var depth = 8;
        var horizontal = Math.abs(a.y - b.y) < 1e-6;
        var side = item.side || (horizontal ? "top" : "left");
        var texts = [];
        var path;
        var bbox;
        var labelX;
        var labelY;
        var labelAnchor = "middle";
        if (horizontal) {
            var x1 = Math.min(a.x, b.x);
            var x2 = Math.max(a.x, b.x);
            var yy = a.y;
            var ym = (x1 + x2) / 2;
            var up = side !== "bottom";
            var d = up ? -depth : depth;
            path = "M " + r2(x1) + " " + r2(yy) +
                " Q " + r2(x1) + " " + r2(yy + d / 2) + " " + r2(x1 + depth / 2) + " " + r2(yy + d / 2) +
                " L " + r2(ym - depth / 2) + " " + r2(yy + d / 2) +
                " Q " + r2(ym) + " " + r2(yy + d / 2) + " " + r2(ym) + " " + r2(yy + d) +
                " Q " + r2(ym) + " " + r2(yy + d / 2) + " " + r2(ym + depth / 2) + " " + r2(yy + d / 2) +
                " L " + r2(x2 - depth / 2) + " " + r2(yy + d / 2) +
                " Q " + r2(x2) + " " + r2(yy + d / 2) + " " + r2(x2) + " " + r2(yy);
            bbox = { x: x1, y: up ? yy - depth : yy, w: x2 - x1, h: depth };
            labelX = ym;
            labelY = up ? yy - depth - 7 : yy + depth + 7;
        } else {
            var y1 = Math.min(a.y, b.y);
            var y2 = Math.max(a.y, b.y);
            var xx = a.x;
            var xm = (y1 + y2) / 2;
            var left = side !== "right";
            var dd = left ? -depth : depth;
            path = "M " + r2(xx) + " " + r2(y1) +
                " Q " + r2(xx + dd / 2) + " " + r2(y1) + " " + r2(xx + dd / 2) + " " + r2(y1 + depth / 2) +
                " L " + r2(xx + dd / 2) + " " + r2(xm - depth / 2) +
                " Q " + r2(xx + dd / 2) + " " + r2(xm) + " " + r2(xx + dd) + " " + r2(xm) +
                " Q " + r2(xx + dd / 2) + " " + r2(xm) + " " + r2(xx + dd / 2) + " " + r2(xm + depth / 2) +
                " L " + r2(xx + dd / 2) + " " + r2(y2 - depth / 2) +
                " Q " + r2(xx + dd / 2) + " " + r2(y2) + " " + r2(xx) + " " + r2(y2);
            bbox = { x: left ? xx - depth : xx, y: y1, w: depth, h: y2 - y1 };
            labelX = left ? xx - depth - 7 : xx + depth + 7;
            labelY = xm;
            labelAnchor = left ? "end" : "start";
        }
        if (item.label !== undefined && item.label !== null && String(item.label) !== "") {
            netAddText(texts, String(item.label), labelX, labelY, 11, 10000,
                { cls: "ccfig-net-label ccfig-net-brace-label", anchor: labelAnchor });
        }
        var boxes = [bbox].concat(netTextUnion(texts));
        return {
            type: "brace", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone, paint: netPaint(item, null),
            path: path, texts: texts, box: netUnion(boxes),
            core: { shape: "rect", x: bbox.x, y: bbox.y, w: bbox.w, h: bbox.h,
                cx: bbox.x + bbox.w / 2, cy: bbox.y + bbox.h / 2 }
        };
    }

    function layoutNetCircle(item, ox, oy) {
        var at = netPoint(item.at, ox, oy);
        var r = netNum(item.r, 10);
        return {
            type: "circle", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone, dashed: !!item.dashed,
            cx: at.x, cy: at.y, r: r, paint: netPaint(item, null),
            texts: [], box: { x: at.x - r, y: at.y - r, w: r * 2, h: r * 2 },
            core: { shape: "circle", cx: at.x, cy: at.y, r: r }
        };
    }

    function netCenter(core) {
        if (!core) return { x: 0, y: 0 };
        return core.shape === "circle" ? { x: core.cx, y: core.cy } :
            { x: core.x + core.w / 2, y: core.y + core.h / 2 };
    }

    function netBoundary(core, toward) {
        if (!core) return { x: toward.x, y: toward.y };
        if (core.shape === "circle") {
            var dx0 = toward.x - core.cx;
            var dy0 = toward.y - core.cy;
            var len0 = Math.sqrt(dx0 * dx0 + dy0 * dy0);
            if (!len0) return { x: core.cx, y: core.cy };
            return { x: core.cx + dx0 / len0 * core.r, y: core.cy + dy0 / len0 * core.r };
        }
        var cx = core.x + core.w / 2;
        var cy = core.y + core.h / 2;
        var dx = toward.x - cx;
        var dy = toward.y - cy;
        if (!dx && !dy) return { x: cx, y: cy };
        var tx = dx ? (core.w / 2) / Math.abs(dx) : Infinity;
        var ty = dy ? (core.h / 2) / Math.abs(dy) : Infinity;
        var t = Math.min(tx, ty);
        return { x: cx + dx * t, y: cy + dy * t };
    }

    function netParseRef(ref, byId, ox, oy) {
        if (Array.isArray(ref)) return { kind: "point", point: netPoint(ref, ox, oy) };
        if (typeof ref !== "string") return { kind: "point", point: { x: 0, y: 0 } };
        var m = /^(.*)\.(top|bottom|left|right)(?::([0-9]*\.?[0-9]+))?$/.exec(ref);
        if (m) {
            var sideItem = byId[m[1]];
            if (!sideItem) return { kind: "point", point: { x: 0, y: 0 } };
            var frac = m[3] === undefined ? 0.5 : parseFloat(m[3]);
            var c = sideItem.core;
            var p;
            if (c.shape === "circle") {
                if (m[2] === "top") p = { x: c.cx - c.r + 2 * c.r * frac, y: c.cy - c.r };
                else if (m[2] === "bottom") p = { x: c.cx - c.r + 2 * c.r * frac, y: c.cy + c.r };
                else if (m[2] === "left") p = { x: c.cx - c.r, y: c.cy - c.r + 2 * c.r * frac };
                else p = { x: c.cx + c.r, y: c.cy - c.r + 2 * c.r * frac };
            } else if (m[2] === "top") p = { x: c.x + c.w * frac, y: c.y };
            else if (m[2] === "bottom") p = { x: c.x + c.w * frac, y: c.y + c.h };
            else if (m[2] === "left") p = { x: c.x, y: c.y + c.h * frac };
            else p = { x: c.x + c.w, y: c.y + c.h * frac };
            return { kind: "side", point: p, item: sideItem };
        }
        var found = byId[ref];
        if (!found) return { kind: "point", point: { x: 0, y: 0 } };
        return { kind: "id", item: found, point: netCenter(found.core) };
    }

    function netDensePoints(group, other) {
        if (!group) return [];
        if (group.type === "neurons") {
            var out = [];
            for (var i = 0; i < group.centers.length; i++) {
                out.push({ x: group.centers[i].x, y: group.centers[i].y, circle: true, r: group.r });
            }
            return out;
        }
        if (group.type === "matrix") {
            var dx = other ? other.core.cx - group.core.cx : 0;
            var dy = other ? other.core.cy - group.core.cy : 0;
            var row = group.rows === 1 && group.cols > 1;
            var col = group.cols === 1 && group.rows > 1;
            var side;
            if (row) side = dy >= 0 ? "bottom" : "top";
            else if (col) side = dx >= 0 ? "right" : "left";
            else side = Math.abs(dx) >= Math.abs(dy) ?
                (dx >= 0 ? "right" : "left") : (dy >= 0 ? "bottom" : "top");
            var pts = [];
            for (var r = 0; r < group.rows; r++) {
                for (var c = 0; c < group.cols; c++) {
                    if (group.rowSkip[r] || group.colSkip[c]) continue;
                    var x = group.x + c * group.cw + group.cw / 2;
                    var y = group.y + r * group.ch + group.ch / 2;
                    if (side === "top") y = group.y;
                    else if (side === "bottom") y = group.y + group.h;
                    else if (side === "left") x = group.x;
                    else x = group.x + group.w;
                    pts.push({ x: x, y: y });
                }
            }
            return pts;
        }
        return [{ x: netCenter(group.core).x, y: netCenter(group.core).y }];
    }

    function layoutNetDense(item, byId, ox, oy) {
        var from = byId[item.from];
        var to = byId[item.to];
        var a = netDensePoints(from, to);
        var b = netDensePoints(to, from);
        var pairs = [];
        var boxes = [];
        for (var i = 0; i < a.length; i++) {
            for (var j = 0; j < b.length; j++) {
                var p = { x: a[i].x, y: a[i].y };
                var q = { x: b[j].x, y: b[j].y };
                var dx = q.x - p.x;
                var dy = q.y - p.y;
                var len = Math.sqrt(dx * dx + dy * dy) || 1;
                if (a[i].circle) {
                    p = { x: p.x + dx / len * a[i].r, y: p.y + dy / len * a[i].r };
                }
                if (b[j].circle) {
                    q = { x: q.x - dx / len * b[j].r, y: q.y - dy / len * b[j].r };
                }
                pairs.push([p, q]);
                boxes.push({ x: Math.min(p.x, q.x), y: Math.min(p.y, q.y),
                    w: Math.abs(q.x - p.x), h: Math.abs(q.y - p.y) });
            }
        }
        return {
            type: "dense", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone, paint: netPaint(item, null),
            pairs: pairs, count: pairs.length,
            texts: [], box: netUnion(boxes),
            core: { shape: "rect", x: 0, y: 0, w: 0, h: 0, cx: 0, cy: 0 }
        };
    }

    function netArrowPoint(arrow, t) {
        if (arrow.curve) {
            var p0 = arrow.points[0], p1 = arrow.points[arrow.points.length - 1], cc = arrow.control;
            var mt = 1 - t;
            return {
                x: mt * mt * p0.x + 2 * mt * t * cc.x + t * t * p1.x,
                y: mt * mt * p0.y + 2 * mt * t * cc.y + t * t * p1.y,
                dx: 2 * mt * (cc.x - p0.x) + 2 * t * (p1.x - cc.x),
                dy: 2 * mt * (cc.y - p0.y) + 2 * t * (p1.y - cc.y)
            };
        }
        var pts = arrow.points;
        var total = 0;
        var lengths = [];
        for (var i = 1; i < pts.length; i++) {
            var dx = pts[i].x - pts[i - 1].x;
            var dy = pts[i].y - pts[i - 1].y;
            var len = Math.sqrt(dx * dx + dy * dy);
            lengths.push(len);
            total += len;
        }
        var want = clamp(t, 0, 1) * total;
        var walked = 0;
        for (var j = 1; j < pts.length; j++) {
            var seg = lengths[j - 1];
            if (want <= walked + seg || j === pts.length - 1) {
                var f = seg ? (want - walked) / seg : 0;
                f = clamp(f, 0, 1);
                return {
                    x: pts[j - 1].x + (pts[j].x - pts[j - 1].x) * f,
                    y: pts[j - 1].y + (pts[j].y - pts[j - 1].y) * f,
                    dx: pts[j].x - pts[j - 1].x,
                    dy: pts[j].y - pts[j - 1].y
                };
            }
            walked += seg;
        }
        return { x: pts[0].x, y: pts[0].y, dx: 1, dy: 0 };
    }

    function layoutNetArrow(item, byId, ox, oy) {
        var A = netParseRef(item.from, byId, ox, oy);
        var B = netParseRef(item.to, byId, ox, oy);
        var pa = A.point;
        var pb = B.point;
        if (A.kind === "id" && B.kind === "id") {
            pa = netBoundary(A.item.core, netCenter(B.item.core));
            pb = netBoundary(B.item.core, netCenter(A.item.core));
        } else if (A.kind === "id") {
            pa = netBoundary(A.item.core, pb);
        } else if (B.kind === "id") {
            pb = netBoundary(B.item.core, pa);
        }
        var arrow = { points: [pa, pb], curve: false, control: null };
        if (Array.isArray(item.via) && item.via.length) {
            for (var vi = 0; vi < item.via.length; vi++) {
                arrow.points.splice(arrow.points.length - 1, 0, netPoint(item.via[vi], ox, oy));
            }
        } else if (typeof item.bend === "number" && item.bend !== 0) {
            var dx = pb.x - pa.x;
            var dy = pb.y - pa.y;
            var len = Math.sqrt(dx * dx + dy * dy) || 1;
            arrow.curve = true;
            arrow.control = {
                x: (pa.x + pb.x) / 2 + dy / len * item.bend,
                y: (pa.y + pb.y) / 2 - dx / len * item.bend
            };
        }
        var texts = [];
        var boxes = [];
        if (arrow.curve) {
            var cx1 = Math.min(pa.x, pb.x, arrow.control.x);
            var cy1 = Math.min(pa.y, pb.y, arrow.control.y);
            var cx2 = Math.max(pa.x, pb.x, arrow.control.x);
            var cy2 = Math.max(pa.y, pb.y, arrow.control.y);
            boxes.push({ x: cx1, y: cy1, w: cx2 - cx1, h: cy2 - cy1 });
        } else {
            var pathBox = netUnion(arrow.points.map(function (p) {
                return { x: p.x, y: p.y, w: 0, h: 0 };
            }));
            boxes.push(pathBox);
        }
        var labelBox = null;
        if (item.label !== undefined && item.label !== null && String(item.label) !== "") {
            var t = clamp(netNum(item.labelAt, 0.5), 0, 1);
            var at = netArrowPoint(arrow, t);
            var nlen = Math.sqrt(at.dx * at.dx + at.dy * at.dy) || 1;
            var side = item.labelSide === "right" ? -1 : 1;
            var lx = at.x + at.dy / nlen * 8 * side;
            var ly = at.y - at.dx / nlen * 8 * side;
            netAddText(texts, String(item.label), lx, ly, 11, 10000,
                { cls: "ccfig-net-label ccfig-net-arrow-label", math: !!item.math });
            var tb = texts[0].bbox;
            labelBox = { x: tb.x - 3, y: tb.y - 2, w: tb.w + 6, h: tb.h + 4 };
            boxes.push(labelBox);
        }
        var boxes2 = boxes.concat(netTextUnion(texts));
        return {
            type: "arrow", id: item.id, step: netNum(item.step, 0),
            color: item.color, tone: item.tone,
            points: arrow.points, curve: arrow.curve, control: arrow.control,
            head: item.head || "end", dashed: !!item.dashed,
            width: netNum(item.width, 1.2), paint: netPaint(item, null),
            labelBox: labelBox, texts: texts, box: netUnion(boxes2),
            core: { shape: "rect", x: 0, y: 0, w: 0, h: 0, cx: 0, cy: 0 }
        };
    }

    function buildNetItems(spec, ox, oy) {
        var input = spec.items || [];
        var groups = [];
        var rest = [];
        for (var i = 0; i < input.length; i++) {
            if (input[i] && input[i].type === "group") groups.push(input[i]);
            else rest.push(input[i]);
        }
        var items = [];
        var byId = {};
        function add(item) {
            if (!item) return;
            items.push(item);
            if (item.id !== undefined) byId[item.id] = item;
        }
        for (var gi = 0; gi < groups.length; gi++) add(layoutNetGroup(groups[gi], ox, oy));

        /* 先把所有形状算出来，箭头和 dense 才能引用后面的元素；但仍按 items 的顺序画。 */
        var prepared = [];
        for (var ri = 0; ri < rest.length; ri++) {
            var one = rest[ri];
            var g = null;
            if (one) {
                if (one.type === "matrix") g = layoutNetMatrix(one, ox, oy);
                else if (one.type === "neurons") g = layoutNetNeurons(one, ox, oy);
                else if (one.type === "box") g = layoutNetBox(one, ox, oy);
                else if (one.type === "op") g = layoutNetOp(one, ox, oy);
                else if (one.type === "text") g = layoutNetText(one, ox, oy);
                else if (one.type === "brace") g = layoutNetBrace(one, ox, oy);
                else if (one.type === "circle") g = layoutNetCircle(one, ox, oy);
            }
            prepared.push(g);
            if (g && g.id !== undefined) byId[g.id] = g;
        }
        var denseResults = [];
        for (var di = 0; di < rest.length; di++) {
            var d = rest[di] && rest[di].type === "dense" ?
                layoutNetDense(rest[di], byId, ox, oy) : null;
            denseResults.push(d);
            if (d && d.id !== undefined) byId[d.id] = d;
        }
        var arrowResults = [];
        for (var ai = 0; ai < rest.length; ai++) {
            var a = rest[ai] && rest[ai].type === "arrow" ?
                layoutNetArrow(rest[ai], byId, ox, oy) : null;
            arrowResults.push(a);
            if (a && a.id !== undefined) byId[a.id] = a;
        }
        for (var oi = 0; oi < rest.length; oi++) {
            if (prepared[oi]) add(prepared[oi]);
            else if (denseResults[oi]) add(denseResults[oi]);
            else if (arrowResults[oi]) add(arrowResults[oi]);
        }
        return { items: items, byId: byId };
    }

    function layoutNet(spec) {
        var first = buildNetItems(spec, 0, 0);
        var boxes = [];
        for (var i = 0; i < first.items.length; i++) boxes.push(first.items[i].box);
        var bbox = netUnion(boxes);
        var width;
        var height;
        var ox = 0;
        var oy = 0;
        if (Array.isArray(spec.size) && spec.size.length === 2) {
            width = spec.size[0];
            height = spec.size[1];
        } else {
            ox = 12 - bbox.x;
            oy = 12 - bbox.y;
            width = Math.ceil(bbox.w + 24);
            height = Math.ceil(bbox.h + 24);
        }
        var built = (ox || oy) ? buildNetItems(spec, ox, oy) : first;
        var texts = [];
        var itemBoxes = [];
        for (var j = 0; j < built.items.length; j++) {
            var item = built.items[j];
            for (var ti = 0; ti < item.texts.length; ti++) texts.push(item.texts[ti]);
            itemBoxes.push({
                id: item.id === undefined ? null : item.id,
                type: item.type,
                x: item.box.x, y: item.box.y, w: item.box.w, h: item.box.h
            });
        }
        return {
            kind: "net", width: width, height: height, ox: ox, oy: oy,
            items: built.items, texts: texts, itemBoxes: itemBoxes,
            bbox: bbox
        };
    }

    function netMathRun(text) {
        var s = String(text);
        var out = "";
        var i = 0;
        while (i < s.length) {
            var ch = s[i];
            if ((ch === "_" || ch === "^") && i + 1 < s.length) {
                var script = ch === "_" ? "sub" : "super";
                i += 1;
                var body = "";
                if (s[i] === "{") {
                    var close = s.indexOf("}", i + 1);
                    if (close < 0) {
                        body = s.slice(i + 1);
                        i = s.length;
                    } else {
                        body = s.slice(i + 1, close);
                        i = close + 1;
                    }
                } else {
                    body = s[i];
                    i += 1;
                }
                out += '<tspan baseline-shift="' + script + '" font-size="0.72em">' +
                    netMathRun(body) + "</tspan>";
            } else if (/[A-Za-z]/.test(ch)) {
                var start = i;
                while (i < s.length && /[A-Za-z]/.test(s[i])) i += 1;
                out += '<tspan font-style="italic">' + esc(s.slice(start, i)) + "</tspan>";
            } else {
                var s0 = i;
                while (i < s.length && !/[A-Za-z_^]/.test(s[i])) i += 1;
                if (i === s0) {
                    out += esc(s[i]);
                    i += 1;
                } else {
                    out += esc(s.slice(s0, i));
                }
            }
        }
        return out;
    }

    function netTextSVG(t) {
        var cls = "ccfig-label ccfig-net-text" + (t.cls ? " " + t.cls : "") +
            (t.math ? " ccfig-net-math" : "") +
            (t.weight === "bold" ? " ccfig-net-bold" : "") +
            (t.onFill ? " ccfig-net-on-fill" : "") +
            (t.paint ? " ccfig-net-colored" + t.paint : "");
        var inner = t.math ? netMathRun(t.text) : inlineSVG(t.text);
        return '<text class="' + cls + '" x="' + r2(t.x) + '" y="' + r2(t.y) +
            '" font-size="' + r2(t.fontSize) + '" text-anchor="' + (t.anchor || "middle") +
            '" dominant-baseline="central">' +
            '<tspan x="' + r2(t.x) + '" y="' + r2(t.y) + '">' + inner + "</tspan></text>";
    }

    function netItemClass(item, focus) {
        var cls = "ccfig-net-item ccfig-net-item-" + item.type + (item.paint || "");
        if (focus && (!item.id || focus.indexOf(item.id) < 0)) cls += " ccfig-net-dim";
        return cls;
    }

    function renderNetMatrix(item, out) {
        if (!item.grid) {
            out.push(rectSVG(item.x, item.y, item.w, item.h,
                "ccfig-net-block" + item.paint, ' rx="2" fill-opacity="' +
                r2(item.fillOpacity) + '"'));
            return;
        }
        for (var i = 0; i < item.cells.length; i++) {
            var cell = item.cells[i];
            if (!cell) continue;
            var extra = cell.fillOpacity !== undefined ?
                ' fill-opacity="' + r2(cell.fillOpacity) + '"' : "";
            out.push(rectSVG(cell.x, cell.y, cell.w, cell.h, cell.fillClass, extra));
            if (cell.masked) {
                out.push(rectSVG(cell.x, cell.y, cell.w, cell.h, "ccfig-net-mask"));
                out.push('<line class="ccfig-net-mask-line" x1="' + r2(cell.x) +
                    '" y1="' + r2(cell.y) + '" x2="' + r2(cell.x + cell.w) +
                    '" y2="' + r2(cell.y + cell.h) + '"/>');
            }
        }
        var hl = item.highlight;
        if (hl) {
            var rows = hl.rows || [];
            var cols = hl.cols || [];
            var cells = hl.cells || [];
            for (var ri = 0; ri < rows.length; ri++) {
                out.push(rectSVG(item.x, item.y + rows[ri] * item.ch, item.w, item.ch,
                    "ccfig-net-highlight ccfig-tone-hot"));
            }
            for (var ci = 0; ci < cols.length; ci++) {
                out.push(rectSVG(item.x + cols[ci] * item.cw, item.y, item.cw, item.h,
                    "ccfig-net-highlight ccfig-tone-hot"));
            }
            for (var ei = 0; ei < cells.length; ei++) {
                var pair = cells[ei];
                if (!Array.isArray(pair) || pair.length < 2) continue;
                out.push(rectSVG(item.x + pair[1] * item.cw, item.y + pair[0] * item.ch,
                    item.cw, item.ch, "ccfig-net-highlight ccfig-tone-hot"));
            }
        }
    }

    function renderNetNeurons(item, out) {
        for (var i = 0; i < item.centers.length; i++) {
            var c = item.centers[i];
            var opacity;
            var paint = item.paint;
            if (item.hasValues) {
                var v = c.value;
                opacity = v === null || v === undefined ? 0 : (item.scale === "div" ? Math.abs(v) : v);
                if (item.scale === "div" && typeof v === "number" && v < 0) {
                    paint = " " + colorClass((item.negColor - 1) % 8);
                }
            } else {
                opacity = 0.12;
            }
            out.push('<circle class="ccfig-net-neuron' + paint + '" cx="' + r2(c.x) +
                '" cy="' + r2(c.y) + '" r="' + r2(item.r) + '" fill-opacity="' +
                r2(opacity || 0) + '"/>');
        }
    }

    function renderNetBox(item, out) {
        var cls = "ccfig-net-box" + item.paint + (item.dashed ? " ccfig-dashed" : "");
        if (item.shape === "trap-up") {
            out.push('<polygon class="' + cls + '" points="' +
                r2(item.x + item.w * 0.25) + "," + r2(item.y) + " " +
                r2(item.x + item.w * 0.75) + "," + r2(item.y) + " " +
                r2(item.x + item.w) + "," + r2(item.y + item.h) + " " +
                r2(item.x) + "," + r2(item.y + item.h) + '"/>');
        } else if (item.shape === "trap-down") {
            out.push('<polygon class="' + cls + '" points="' +
                r2(item.x) + "," + r2(item.y) + " " +
                r2(item.x + item.w) + "," + r2(item.y) + " " +
                r2(item.x + item.w * 0.75) + "," + r2(item.y + item.h) + " " +
                r2(item.x + item.w * 0.25) + "," + r2(item.y + item.h) + '"/>');
        } else {
            out.push(rectSVG(item.x, item.y, item.w, item.h, cls,
                ' rx="' + (item.shape === "round" ? 10 : 3) + '"'));
        }
    }

    function renderNetArrow(item, out) {
        var d;
        if (item.curve) {
            var p0 = item.points[0];
            var p1 = item.points[item.points.length - 1];
            d = "M " + r2(p0.x) + " " + r2(p0.y) + " Q " + r2(item.control.x) + " " +
                r2(item.control.y) + " " + r2(p1.x) + " " + r2(p1.y);
        } else {
            d = item.points.map(function (p, i) {
                return (i ? " L " : "M ") + r2(p.x) + " " + r2(p.y);
            }).join("");
        }
        out.push('<path class="ccfig-net-arrow' + item.paint +
            (item.dashed ? " ccfig-dashed" : "") + '" d="' + d +
            '" stroke-width="' + r2(item.width) + '"/>');
        var headCls = "ccfig-net-arrowhead" + item.paint;
        var n = item.points.length;
        if (item.head === "end" || item.head === "both") {
            var end = item.points[n - 1];
            var prev = item.curve ? item.control : item.points[n - 2];
            out.push(arrowHead(end.x, end.y, end.x - prev.x, end.y - prev.y, headCls));
        }
        if (item.head === "both") {
            var start = item.points[0];
            var next = item.curve ? item.control : item.points[1];
            out.push(arrowHead(start.x, start.y, start.x - next.x, start.y - next.y, headCls));
        }
        if (item.labelBox) {
            out.push(rectSVG(item.labelBox.x, item.labelBox.y, item.labelBox.w,
                item.labelBox.h, "ccfig-net-arrow-label-bg", ' rx="3"'));
        }
    }

    function renderNet(spec, step, L) {
        var out = [svgOpen(L.width, L.height, spec)];
        var focus = null;
        var steps = spec.steps || [];
        var source = spec.static ? steps[0] : steps[step];
        if (source && Array.isArray(source.focus)) focus = source.focus;
        for (var i = 0; i < L.items.length; i++) {
            var item = L.items[i];
            if (item.step > step) continue;
            var cls = netItemClass(item, focus);
            out.push('<g class="' + cls + '"' +
                (item.id !== undefined ? ' data-id="' + attr(item.id) + '"' : "") +
                (item.step === step ? ' data-step="' + step + '"' : "") + ">");
            if (item.type === "matrix") renderNetMatrix(item, out);
            else if (item.type === "neurons") renderNetNeurons(item, out);
            else if (item.type === "box") renderNetBox(item, out);
            else if (item.type === "op") {
                out.push('<circle class="ccfig-net-op' + item.paint + '" cx="' + r2(item.cx) +
                    '" cy="' + r2(item.cy) + '" r="' + r2(item.r) + '"/>');
            } else if (item.type === "arrow") renderNetArrow(item, out);
            else if (item.type === "dense") {
                for (var di = 0; di < item.pairs.length; di++) {
                    out.push('<line class="ccfig-net-dense" x1="' + r2(item.pairs[di][0].x) +
                        '" y1="' + r2(item.pairs[di][0].y) + '" x2="' + r2(item.pairs[di][1].x) +
                        '" y2="' + r2(item.pairs[di][1].y) + '"/>');
                }
            } else if (item.type === "group") {
                out.push(rectSVG(item.x, item.y, item.w, item.h,
                    "ccfig-net-group" + (item.paint || ""), ' rx="6"'));
            } else if (item.type === "brace") {
                out.push('<path class="ccfig-net-brace' + (item.paint || "") +
                    '" d="' + item.path + '"/>');
            } else if (item.type === "circle") {
                out.push('<circle class="ccfig-net-circle' + item.paint +
                    (item.dashed ? " ccfig-dashed" : "") + '" cx="' + r2(item.cx) +
                    '" cy="' + r2(item.cy) + '" r="' + r2(item.r) + '"/>');
            }
            for (var ti = 0; ti < item.texts.length; ti++) {
                out.push(netTextSVG(item.texts[ti]));
            }
            out.push("</g>");
        }
        out.push("</svg>");
        return out.join("");
    }


    /* ------------------------------------------------------------------ *
     * layout
     * ------------------------------------------------------------------ */

    function layout(spec) {
        if (!spec || !spec.kind) throw new Error("figure has no kind");
        if (spec.kind === "seq") return layoutSeq(spec);
        if (spec.kind === "grid") return layoutGrid(spec);
        if (spec.kind === "flow") return layoutFlow(spec);
        if (spec.kind === "chart") return layoutChart(spec);
        if (spec.kind === "net") return layoutNet(spec);
        throw new Error("unknown figure kind: " + spec.kind);
    }

    /* ------------------------------------------------------------------ *
     * renderSVG
     * ------------------------------------------------------------------ */

    function renderSeq(spec, step, L, focus) {
        var out = [svgOpen(L.width, L.height, spec)];
        var i;
        var r;
        var staticFig = !!spec.static || (spec.steps || []).length <= 1;
        var focused = staticFig && typeof focus === "number" && focus >= 0 && focus < L.rows.length;
        /* 泳道头 */
        for (i = 0; i < L.lanes.length; i++) {
            var lane = L.lanes[i];
            var role = lane.role || "thread";
            out.push(rectSVG(L.left[i] + 4, 5, L.laneWidths[i] - 8, L.headerH - 12,
                "ccfig-lane-head ccfig-role-" + role));
            out.push(textSVG(L.centers[i], L.headerH / 2 - 1, lane.label || "",
                Math.max(10, L.labelFont), "ccfig-label ccfig-lane-title"));
        }

        for (r = 0; r <= Math.min(step, L.rows.length - 1); r++) {
            var row = L.rows[r];
            var isCurrent = staticFig ? (focused && r === focus) : r === step;
            if (isCurrent) {
                out.push(rectSVG(L.margin, row.top, L.width - L.margin * 2, row.height,
                    "ccfig-row-current"));
            }
            if (L.hasRowLabel && spec.steps[r] && spec.steps[r].label) {
                out.push(textSVG(L.margin + L.labelColW - 8, row.center,
                    spec.steps[r].label, L.labelFont, "ccfig-label ccfig-step-label", "end"));
            }
            /* 生命线 */
            for (i = 0; i < L.lanes.length; i++) {
                var id = L.lanes[i].id;
                if (r < L.startStep[id]) continue;
                var sb = row.statusBefore[id];
                var sa = row.statusAfter[id];
                if (sb === "done") continue;
                var y1 = row.top;
                var y2 = row.top + row.height;
                var status = sa === "new" ? "running" : sa;
                if (sa === "done") {
                    y2 = row.center;
                    status = sb;
                } else if (r === L.startStep[id]) {
                    y1 = row.center;
                }
                out.push('<line class="ccfig-lifeline ccfig-life-' + status + '" x1="' +
                    r2(L.centers[i]) + '" y1="' + r2(y1) + '" x2="' + r2(L.centers[i]) +
                    '" y2="' + r2(y2) + '"/>');
            }
            /* 操作 */
            for (var oi = 0; oi < row.ops.length; oi++) {
                var op = row.ops[oi];
                var ds = isCurrent && !staticFig ? ' data-step="' + r + '"' : "";
                if (op.type === "at") {
                    out.push('<g class="ccfig-op-group' + toneClass(op.tone) + '"' + ds + ">");
                    out.push(rectSVG(op.x, op.y, op.w, op.h, "ccfig-op", ' rx="4"'));
                    out.push(textSVG(op.x + op.w / 2, op.y + op.h / 2, op.text, op.font,
                        "ccfig-text ccfig-op-text"));
                    out.push("</g>");
                } else if (op.type === "span") {
                    out.push('<g class="ccfig-span-group' + toneClass(op.tone) + '"' + ds + ">");
                    out.push(rectSVG(op.x, op.y, op.w, op.h, "ccfig-span", ' rx="8"'));
                    out.push(textSVG(op.x + op.w / 2, op.y + op.h / 2, op.text, op.font,
                        "ccfig-span-text"));
                    out.push("</g>");
                } else if (op.type === "arrow") {
                    out.push('<g class="ccfig-arrow-group' + toneClass(op.tone) + '"' + ds + ">");
                    out.push('<line class="ccfig-arrow-line' + (op.dashed ? " ccfig-dashed" : "") +
                        '" x1="' + r2(op.x1) + '" y1="' + r2(op.y1) + '" x2="' + r2(op.x2) +
                        '" y2="' + r2(op.y2) + '"/>');
                    var dx = op.x2 - op.x1;
                    var dy = op.y2 - op.y1;
                    out.push(arrowHead(op.x2, op.y2, dx, dy, "ccfig-arrowhead"));
                    var lab = op.label;
                    out.push(rectSVG(lab.x, lab.y, lab.w, lab.h, "ccfig-arrow-label-bg", ' rx="3"'));
                    out.push(textSVG(lab.cx, lab.cy, lab.text, op.font, "ccfig-label ccfig-arrow-label"));
                    out.push("</g>");
                }
            }
        }

        /* state 面板 */
        if (L.stateCells.length) {
            var values = {};
            var changed = {};
            for (i = 0; i < L.state.length; i++) values[L.state[i].id] = L.state[i].value;
            var upTo = focused ? focus : step;
            for (r = 0; r <= Math.min(upTo, L.rows.length - 1); r++) {
                var set = L.rows[r] ? (spec.steps[r].set || {}) : {};
                for (var key in set) values[key] = set[key];
                if (r === upTo && (!staticFig || focused)) {
                    for (var ck in set) changed[ck] = true;
                }
            }
            for (i = 0; i < L.stateCells.length; i++) {
                var sc = L.stateCells[i];
                var text = sc.label + " = " + (values[sc.id] === undefined ? "" : values[sc.id]);
                out.push('<g class="ccfig-state' + (changed[sc.id] ? " ccfig-flash" : "") + '">');
                out.push(rectSVG(sc.x, sc.y, sc.w, sc.h, "ccfig-state-cell", ' rx="3"'));
                out.push(textSVG(sc.x + sc.w / 2, sc.y + sc.h / 2, text, sc.font,
                    "ccfig-label ccfig-state-text"));
                out.push("</g>");
            }
        }

        out.push("</svg>");
        return out.join("");
    }

    function renderGrid(spec, step, L) {
        var out = [svgOpen(L.width, L.height, spec)];
        var i;
        /* 列号 */
        for (i = 0; i < L.colLabels.length; i++) {
            out.push(textSVG(L.colX(i) + L.cell / 2, L.top - 8,
                String(L.colLabels[i]), 10, "ccfig-label ccfig-axis-label"));
        }
        /* 行名 */
        for (i = 0; i < L.rows.length; i++) {
            out.push(textSVG(L.margin + L.rowLabelW - 8, L.rowY(i) + L.cell / 2,
                L.rows[i].label || "", 12, "ccfig-label ccfig-row-label", "end"));
        }
        /* brackets */
        for (i = 0; i < L.brackets.length; i++) {
            var br = L.brackets[i];
            if (br.below) {
                out.push('<path class="ccfig-bracket" d="M ' + r2(br.x1) + ' ' + r2(br.y - 6) +
                    ' L ' + r2(br.x1) + ' ' + r2(br.y) + ' L ' + r2(br.x2) + ' ' + r2(br.y) +
                    ' L ' + r2(br.x2) + ' ' + r2(br.y - 6) + '"/>');
                out.push(textSVG((br.x1 + br.x2) / 2, br.y + 18, br.label, 11,
                    "ccfig-label ccfig-bracket-label"));
            } else {
                out.push('<path class="ccfig-bracket" d="M ' + r2(br.x1) + ' ' + r2(br.y + 6) +
                    ' L ' + r2(br.x1) + ' ' + r2(br.y) + ' L ' + r2(br.x2) + ' ' + r2(br.y) +
                    ' L ' + r2(br.x2) + ' ' + r2(br.y + 6) + '"/>');
                out.push(textSVG((br.x1 + br.x2) / 2, br.y - 9, br.label, 11,
                    "ccfig-label ccfig-bracket-label"));
            }
        }

        /* 累积上色 */
        var fill = [];
        var text = [];
        for (var r = 0; r < L.rows.length; r++) {
            fill.push([]);
            text.push([]);
            for (var c = 0; c < L.cols; c++) {
                fill[r].push(null);
                text[r].push(L.cells[r][c].text);
            }
        }
        var marks = [];
        var changedCells = {};
        for (var s = 0; s <= Math.min(step, (spec.steps || []).length - 1); s++) {
            var st = spec.steps[s];
            var paints = st.paint || [];
            for (i = 0; i < paints.length; i++) {
                var p = paints[i];
                var rr = parseRange(p.r, L.rows.length, "row");
                var cc = parseRange(p.c, L.cols, "column");
                for (var y = rr[0]; y <= rr[1]; y++) {
                    for (var x = cc[0]; x <= cc[1]; x++) {
                        if (y < 0 || y >= L.rows.length || x < 0 || x >= L.cols) continue;
                        fill[y][x] = p.key === null || p.key === undefined ? null : p.key;
                        if (p.text !== undefined) text[y][x] = p.text;
                        if (s === step) changedCells[y + "," + x] = true;
                    }
                }
            }
            if (s === step) {
                var markList = st.mark || [];
                for (i = 0; i < markList.length; i++) {
                    var mk = markList[i];
                    var mr = parseRange(mk.r, L.rows.length, "row");
                    var mc = parseRange(mk.c, L.cols, "column");
                    for (var my = mr[0]; my <= mr[1]; my++) {
                        for (var mx = mc[0]; mx <= mc[1]; mx++) {
                            if (my < 0 || my >= L.rows.length || mx < 0 || mx >= L.cols) continue;
                            marks.push({ r: my, c: mx, tone: mk.tone || "hot" });
                        }
                    }
                }
            }
        }
        var legendIndex = {};
        for (i = 0; i < (spec.legend || []).length; i++) legendIndex[spec.legend[i].key] = i;

        for (r = 0; r < L.rows.length; r++) {
            for (c = 0; c < L.cols; c++) {
                var cell = L.cells[r][c];
                var key = fill[r][c];
                var cls = "ccfig-cell";
                var extra = "";
                if (key !== null && key !== undefined) {
                    var idx = legendIndex[key];
                    cls += " ccfig-filled " + colorClass(idx === undefined ? 0 : idx);
                }
                var cds = changedCells[r + "," + c] ? ' data-step="' + step + '"' : "";
                out.push(rectSVG(cell.x, cell.y, cell.w, cell.h, cls, cds));
                if (text[r][c] !== null && text[r][c] !== undefined && String(text[r][c]) !== "") {
                    var dark = key !== null && key !== undefined && legendIndex[key] === 3;
                    var onColor = key !== null && key !== undefined ? " ccfig-on-color" : "";
                    out.push(textSVG(cell.x + cell.w / 2, cell.y + cell.h / 2,
                        String(text[r][c]), cellFontFor(text[r][c], cell.w),
                        "ccfig-label ccfig-cell-text" + onColor +
                        (dark ? " ccfig-dark-text" : ""), "middle", true));
                }
            }
        }
        for (i = 0; i < marks.length; i++) {
            var m = marks[i];
            var rct = L.cells[m.r][m.c];
            out.push(rectSVG(rct.x + 1, rct.y + 1, rct.w - 2, rct.h - 2,
                "ccfig-mark" + toneClass(m.tone), ' rx="2" fill="none"'));
        }

        /* 图例 */
        for (i = 0; i < L.legend.length; i++) {
            var item = L.legend[i];
            out.push(rectSVG(item.x, item.y + 2, 12, 12, "ccfig-swatch " + colorClass(item.index), ' rx="2"'));
            out.push(textSVG(item.x + 16, item.y + 9, item.label, L.legendFont,
                "ccfig-label ccfig-legend-label", "start"));
        }
        out.push("</svg>");
        return out.join("");
    }

    function nodePath(node) {
        var pts = node.points.map(function (p, i) {
            return (i ? " L " : "M ") + r2(p.x) + " " + r2(p.y);
        }).join("");
        return pts;
    }

    function renderFlow(spec, step, L) {
        var out = [svgOpen(L.width, L.height, spec)];
        var i;
        /* 分区背景 */
        for (i = 0; i < L.bands.length; i++) {
            var band = L.bands[i];
            out.push(rectSVG(band.x, band.y, band.w, band.h,
                "ccfig-band ccfig-band-" + ((band.index % 3) + 1), ' rx="4"'));
            out.push(textSVG(band.x + 6, band.y + band.h / 2, band.label, L.bandFont,
                "ccfig-label ccfig-band-label", "start"));
        }

        /* 计算每一步的可见性、tone、sub、队列 */
        var visibleNodes = {};
        var visibleEdges = {};
        var tone = {};
        var subs = {};
        var queues = {};
        for (i = 0; i < L.nodes.length; i++) {
            visibleNodes[L.nodes[i].id] = !L.nodes[i].hidden;
            subs[L.nodes[i].id] = L.nodes[i].sub;
        }
        for (i = 0; i < L.edges.length; i++) visibleEdges[L.edges[i].id] = !L.edges[i].hidden;
        for (var s = 0; s <= Math.min(step, (spec.steps || []).length - 1); s++) {
            var st = spec.steps[s] || {};
            var show = st.show || [];
            var hide = st.hide || [];
            for (i = 0; i < show.length; i++) {
                visibleNodes[show[i]] = true;
                visibleEdges[show[i]] = true;
            }
            for (i = 0; i < hide.length; i++) {
                visibleNodes[hide[i]] = false;
                visibleEdges[hide[i]] = false;
            }
            if (st.tone) {
                for (var tid in st.tone) {
                    if (st.tone[tid] === null) delete tone[tid];
                    else tone[tid] = st.tone[tid];
                }
            }
            if (st.set) {
                for (var sid in st.set) subs[sid] = st.set[sid];
            }
            if (st.queue) {
                for (var qid in st.queue) queues[qid] = st.queue[qid];
            }
        }
        var current = spec.steps[Math.min(step, (spec.steps || []).length - 1)] || {};
        var hi = {};
        for (i = 0; i < (current.hi || []).length; i++) hi[current.hi[i]] = true;

        /* 边 */
        for (i = 0; i < L.edges.length; i++) {
            var edge = L.edges[i];
            if (!visibleEdges[edge.id]) continue;
            if (!visibleNodes[edge.from] || !visibleNodes[edge.to]) continue;
            var cls = "ccfig-edge" + (edge.dashed ? " ccfig-dashed" : "") + toneClass(tone[edge.id]) +
                (hi[edge.id] ? " ccfig-hi" : "");
            var ds = hi[edge.id] ? ' data-step="' + step + '"' : "";
            out.push('<g class="ccfig-edge-group' + toneClass(tone[edge.id]) + '"' + ds + ">");
            out.push('<path class="ccfig-edge-path ' + cls + '" data-edge="' + attr(edge.id) +
                '" d="' + nodePath(edge) + '"/>');
            if (edge.arrow === "end" || edge.arrow === "both") {
                var n = edge.points.length;
                out.push(arrowHead(edge.points[n - 1].x, edge.points[n - 1].y,
                    edge.points[n - 1].x - edge.points[n - 2].x,
                    edge.points[n - 1].y - edge.points[n - 2].y, "ccfig-arrowhead"));
            }
            if (edge.arrow === "both") {
                out.push(arrowHead(edge.points[0].x, edge.points[0].y,
                    edge.points[0].x - edge.points[1].x,
                    edge.points[0].y - edge.points[1].y, "ccfig-arrowhead"));
            }
            if (edge.label.text) {
                out.push(rectSVG(edge.label.x, edge.label.y, edge.label.w, edge.label.h,
                    "ccfig-edge-label-bg", ' rx="3"'));
                out.push(textSVG(edge.label.x + edge.label.w / 2, edge.label.y + edge.label.h / 2,
                    edge.label.text, L.labelFont, "ccfig-label ccfig-edge-label"));
            }
            out.push("</g>");
        }

        /* 节点 */
        for (i = 0; i < L.nodes.length; i++) {
            var node = L.nodes[i];
            if (!visibleNodes[node.id]) continue;
            var nodeCls = "ccfig-node-group" + toneClass(tone[node.id]) +
                (hi[node.id] ? " ccfig-hi" : "");
            var nds = hi[node.id] ? ' data-step="' + step + '"' : "";
            out.push('<g class="' + nodeCls + '"' + nds + ">");
            if (node.shape !== "note") {
                var shapeCls = "ccfig-node ccfig-shape-" + node.shape;
                var rx = node.shape === "round" ? 18 : (node.shape === "queue" ? 5 : 4);
                out.push(rectSVG(node.x, node.y, node.w, node.h, shapeCls, ' rx="' + rx + '"'));
                if (node.shape === "store") {
                    out.push('<line class="ccfig-store-line" x1="' + r2(node.x + 5) + '" y1="' +
                        r2(node.y + 8) + '" x2="' + r2(node.x + node.w - 5) + '" y2="' +
                        r2(node.y + 8) + '"/>');
                }
            }
            out.push(textSVG(node.x + node.w / 2, node.labelY, node.label, node.font,
                "ccfig-label ccfig-node-label"));
            if (subs[node.id]) {
                out.push(textSVG(node.x + node.w / 2, node.subY, subs[node.id],
                    node.subFont, "ccfig-label ccfig-node-sub"));
            }
            if (node.shape === "queue") {
                var q = queues[node.id] || [];
                var slots = node.slots;
                var slotW = (node.w - 12) / slots;
                for (var sl = 0; sl < slots; sl++) {
                    var sx = node.x + 6 + sl * slotW;
                    out.push(rectSVG(sx, node.slotY, slotW - 2, 20, "ccfig-slot", ' rx="2"'));
                    if (q[sl] !== undefined) {
                        out.push(textSVG(sx + (slotW - 2) / 2, node.slotY + 10, String(q[sl]), L.slotFont,
                            "ccfig-label ccfig-slot-text"));
                    }
                }
            }
            out.push("</g>");
        }

        /* 当前步的 token */
        var tokens = current.token || [];
        for (i = 0; i < tokens.length; i++) {
            var token = tokens[i];
            var e = L.edgesById[token.edge];
            if (!e) continue;
            var tw = textWidth(token.label || "", L.labelFont, false) + 10;
            var tx = e.token.x;
            var ty = e.token.y;
            out.push('<g class="ccfig-token" data-edge="' + attr(token.edge) + '" data-x="' +
                r2(tx) + '" data-y="' + r2(ty) + '" transform="translate(0,0)">');
            out.push(rectSVG(tx - tw / 2, ty - 8, tw, 16, "ccfig-token-bg", ' rx="8"'));
            out.push(textSVG(tx, ty, token.label || "", L.labelFont, "ccfig-label ccfig-token-text"));
            out.push("</g>");
        }
        out.push("</svg>");
        return out.join("");
    }

    function niceLabel(value) {
        return String(Math.round(value * 1000) / 1000);
    }

    function roundedBarPath(x, y, w, h) {
        var radius = Math.min(4, w / 2, h);
        return "M " + r2(x) + " " + r2(y + radius) +
            " Q " + r2(x) + " " + r2(y) + " " + r2(x + radius) + " " + r2(y) +
            " L " + r2(x + w - radius) + " " + r2(y) +
            " Q " + r2(x + w) + " " + r2(y) + " " + r2(x + w) + " " + r2(y + radius) +
            " L " + r2(x + w) + " " + r2(y + h) +
            " L " + r2(x) + " " + r2(y + h) + " Z";
    }

    function renderChart(spec, step, L) {
        var out = [svgOpen(L.width, L.height, spec)];
        var i;
        /* 网格 */
        for (i = 0; i < L.ticks.length; i++) {
            var ty = L.yPos(L.ticks[i]);
            out.push('<line class="ccfig-grid-line" x1="' + r2(L.left) + '" y1="' + r2(ty) +
                '" x2="' + r2(L.left + L.plotW) + '" y2="' + r2(ty) + '"/>');
            out.push(textSVG(L.left - 8, ty, niceLabel(L.ticks[i]), 11,
                "ccfig-label ccfig-tick-label", "end"));
        }
        out.push('<line class="ccfig-axis" x1="' + r2(L.left) + '" y1="' + r2(L.top) +
            '" x2="' + r2(L.left) + '" y2="' + r2(L.top + L.plotH) + '"/>');
        out.push('<line class="ccfig-axis" x1="' + r2(L.left) + '" y1="' + r2(L.top + L.plotH) +
            '" x2="' + r2(L.left + L.plotW) + '" y2="' + r2(L.top + L.plotH) + '"/>');

        /* x 轴刻度值 / 柱状图类别名 */
        for (i = 0; i < L.xTicks.length; i++) {
            var xt = L.xTicks[i];
            out.push('<line class="ccfig-axis-tick" x1="' + r2(xt.x) + '" y1="' +
                r2(L.top + L.plotH) + '" x2="' + r2(xt.x) + '" y2="' +
                r2(L.top + L.plotH + 4) + '"/>');
            for (var xl = 0; xl < xt.lines.length; xl++) {
                out.push(textSVG(xt.x, xt.y + xl * 12, xt.lines[xl], 10,
                    "ccfig-label ccfig-tick-label"));
            }
        }

        if (spec.x && spec.x.label) {
            out.push(textSVG(L.left + L.plotW / 2, L.height - 10, spec.x.label, 12,
                "ccfig-label ccfig-axis-title"));
        }
        if (spec.y && spec.y.label) {
            var yLabel = spec.y.label + (spec.y.unit ? "（" + spec.y.unit + "）" : "");
            out.push('<g transform="translate(16,' + r2(L.top + L.plotH / 2) + ') rotate(-90)">' +
                textSVG(0, 0, yLabel, 12, "ccfig-label ccfig-axis-title") + "</g>");
        }

        /* 图例 */
        for (i = 0; i < L.legend.length; i++) {
            var lg = L.legend[i];
            out.push(rectSVG(lg.x, lg.y, 10, 10, "ccfig-swatch " + colorClass(lg.index), ' rx="2"'));
            out.push(textSVG(lg.x + 14, lg.y + 6, lg.label, 11,
                "ccfig-label ccfig-legend-label", "start"));
        }

        if (L.type === "bar") {
            for (i = 0; i < L.bars.length; i++) {
                var bar = L.bars[i];
                out.push('<path class="ccfig-bar ' + colorClass(bar.series) + '" d="' +
                    roundedBarPath(bar.x, bar.y, bar.w, Math.max(0, bar.h)) + '"/>');
            }
            for (i = 0; i < L.valueLabels.length; i++) {
                var vl = L.valueLabels[i];
                out.push(textSVG(vl.x, vl.y, vl.text, 10,
                    "ccfig-label ccfig-value-label"));
            }
            for (i = 0; i < L.bars.length; i++) {
                var b = L.bars[i];
                out.push('<rect class="ccfig-hit" x="' + r2(b.x - 2) + '" y="' + r2(L.top) +
                    '" width="' + r2(b.w + 4) + '" height="' + r2(L.plotH) +
                    '" data-bar="' + i + '"/>');
            }
        } else {
            for (i = 0; i < L.series.length; i++) {
                var pts = [];
                for (var j = 0; j < L.rows.length; j++) {
                    var p = L.points[j * L.series.length + i];
                    pts.push(r2(p.x) + "," + r2(p.y));
                }
                out.push('<polyline class="ccfig-line ' + colorClass(i) + '" points="' +
                    pts.join(" ") + '"/>');
                for (j = 0; j < L.rows.length; j++) {
                    var pt = L.points[j * L.series.length + i];
                    out.push('<circle class="ccfig-point ' + colorClass(i) + '" cx="' + r2(pt.x) +
                        '" cy="' + r2(pt.y) + '" r="4"/>');
                }
            }
            for (i = 0; i < L.rows.length; i++) {
                var slot = L.plotW / Math.max(1, L.rows.length);
                var hx = L.rows.length <= 1 ? L.left + L.plotW / 2 - slot / 2 : L.xPos(i) - slot / 2;
                out.push('<rect class="ccfig-hit" x="' + r2(hx) + '" y="' + r2(L.top) +
                    '" width="' + r2(slot) + '" height="' + r2(L.plotH) + '" data-x="' + i + '"/>');
            }
            for (i = 0; i < L.endLabels.length; i++) {
                var el = L.endLabels[i];
                out.push(textSVG(el.x, el.y, el.text, 11,
                    "ccfig-label ccfig-end-label " + colorClass(el.index), "start"));
            }
            out.push('<line class="ccfig-guide" x1="0" y1="' + r2(L.top) + '" x2="0" y2="' +
                r2(L.top + L.plotH) + '"/>');
        }
        out.push('<g class="ccfig-tooltip"><rect class="ccfig-tooltip-bg" x="0" y="0" width="1" height="1" rx="4"/>' +
            '<text class="ccfig-label ccfig-tooltip-text" x="0" y="0"></text></g>');
        out.push("</svg>");
        return out.join("");
    }

    function renderSVG(spec, step, focus) {
        var L = layout(spec);
        var last = spec.kind === "chart" ? 0 : Math.max(0, (spec.steps || []).length - 1);
        var s = clamp(Math.trunc(step === undefined ? 0 : step), 0, last);
        if (spec.kind === "seq") return renderSeq(spec, s, L, focus);
        if (spec.kind === "grid") return renderGrid(spec, s, L);
        if (spec.kind === "flow") return renderFlow(spec, s, L);
        if (spec.kind === "net") return renderNet(spec, s, L);
        return renderChart(spec, s, L);
    }

    if (typeof module !== "undefined" && module.exports) {
        module.exports = {
            textWidth: textWidth,
            layout: layout,
            renderSVG: renderSVG
        };
    }

    if (typeof document === "undefined") return;

    /* ------------------------------------------------------------------ *
     * 浏览器部分
     * ------------------------------------------------------------------ */

    var REDUCED = typeof window !== "undefined" && typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    var ICONS = {
        replay: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5V2L7 6l5 4V7a5 5 0 1 1-5 5H5a7 7 0 1 0 7-7z"/></svg>',
        prev: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5h2v14H6zM19 5l-10 7 10 7z"/></svg>',
        play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4l13 8-13 8z"/></svg>',
        pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>',
        next: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16 5h2v14h-2zM5 5l10 7-10 7z"/></svg>'
    };

    var figures = {};
    var api = { setStep: setFigureStep, getStep: getFigureStep, figures: figures };
    window.ccfig = api;

    function setFigureStep(id, step) {
        if (figures[id] && figures[id].setStep) figures[id].setStep(step);
    }

    function getFigureStep(id) {
        return figures[id] ? figures[id].step : 0;
    }

    function isStatic(spec) {
        if (spec.kind === "chart") return true;
        return !!spec.static || (spec.steps || []).length <= 1;
    }

    function initFigure(fig) {
        var stage = fig.querySelector(".ccfig-stage");
        var script = fig.querySelector(".ccfig-spec");
        if (!stage || !script) return;
        var spec;
        try {
            spec = JSON.parse(script.textContent);
        } catch (err) {
            stage.textContent = "图的数据读不出来：" + err.message;
            return;
        }
        var steps = spec.kind === "chart" ? [] : (spec.steps || []);
        var staticFig = isStatic(spec);
        var last = spec.kind === "chart" ? 0 : Math.max(0, steps.length - 1);
        var state = {
            spec: spec,
            step: staticFig ? last : 0,
            playing: false,
            autoplay: !staticFig && !REDUCED,
            visible: false,
            timer: null,
            hold: null,
            setStep: null
        };

        var controls = null;
        var counter = null;
        var note = null;
        var playButton = null;

        if (!staticFig) {
            controls = document.createElement("div");
            controls.className = "ccfig-controls";
            controls.setAttribute("role", "group");
            controls.setAttribute("aria-label", "图播放控制");
            controls.innerHTML =
                '<button type="button" class="ccfig-btn" data-act="replay" aria-label="重播" title="重播">' +
                ICONS.replay + '</button>' +
                '<button type="button" class="ccfig-btn" data-act="prev" aria-label="上一步" title="上一步">' +
                ICONS.prev + '</button>' +
                '<button type="button" class="ccfig-btn" data-act="play" aria-label="播放" title="播放">' +
                ICONS.play + '</button>' +
                '<button type="button" class="ccfig-btn" data-act="next" aria-label="下一步" title="下一步">' +
                ICONS.next + '</button>' +
                '<span class="ccfig-counter" aria-label="步数"></span>';
            stage.insertAdjacentElement("afterend", controls);
            counter = controls.querySelector(".ccfig-counter");
            playButton = controls.querySelector('[data-act="play"]');
            note = document.createElement("div");
            note.className = "ccfig-note";
            note.setAttribute("aria-live", "polite");
            controls.insertAdjacentElement("afterend", note);
        }

        /* 静态泳道图一次画出所有行；每一步的 note 不再轮播，改成悬停（手机上点一下）某一行时显示。 */
        var hoverSeq = staticFig && spec.kind === "seq" && steps.length > 1 &&
            steps.some(function (s) { return !!s.note; });
        var HOVER_HINT = "鼠标移到某一行上（手机上点一下），看这一步的说明";
        if (hoverSeq) {
            var seqLayout = layout(spec);
            note = document.createElement("div");
            note.className = "ccfig-note ccfig-note-hint";
            note.setAttribute("aria-live", "polite");
            stage.insertAdjacentElement("afterend", note);
            var rowAt = function (event) {
                var svg = stage.querySelector("svg");
                if (!svg) return -1;
                var box = svg.getBoundingClientRect();
                if (!box.height) return -1;
                var y = (event.clientY - box.top) * seqLayout.height / box.height;
                for (var k = 0; k < seqLayout.rows.length; k++) {
                    var row = seqLayout.rows[k];
                    if (y >= row.top && y < row.top + row.height) return k;
                }
                return -1;
            };
            var focusRow = function (k) {
                var next = k >= 0 ? k : undefined;
                if (next === state.focus) return;
                state.focus = next;
                draw();
            };
            stage.addEventListener("mousemove", function (event) { focusRow(rowAt(event)); });
            stage.addEventListener("mouseleave", function () { focusRow(-1); });
            stage.addEventListener("click", function (event) {
                var k = rowAt(event);
                focusRow(k === state.focus ? -1 : k);
            });
        }

        function draw() {
            stage.innerHTML = renderSVG(spec, state.step, state.focus);
            if (!REDUCED) {
                var fresh = stage.querySelectorAll('[data-step="' + state.step + '"]');
                for (var i = 0; i < fresh.length; i++) fresh[i].classList.add("ccfig-fade");
            }
            if (counter) counter.textContent = (state.step + 1) + " / " + steps.length;
            if (note && hoverSeq) {
                var focusNote = state.focus !== undefined && steps[state.focus] ? (steps[state.focus].note || "") : "";
                note.textContent = focusNote || HOVER_HINT;
                note.classList.toggle("ccfig-note-hint", !focusNote);
            } else if (note) {
                note.textContent = steps[state.step] ? (steps[state.step].note || "") : "";
            }
            if (playButton) {
                var playing = state.playing;
                playButton.setAttribute("aria-label", playing ? "暂停" : "播放");
                playButton.setAttribute("title", playing ? "暂停" : "播放");
                playButton.innerHTML = playing ? ICONS.pause : ICONS.play;
            }
            if (!staticFig && !REDUCED) animateTokens(state.step);
            if (spec.kind === "chart") {
                var chartNote = fig.querySelector(".ccfig-chart-note");
                if (spec.note && !chartNote) {
                    chartNote = document.createElement("div");
                    chartNote.className = "ccfig-chart-note";
                    chartNote.textContent = spec.note;
                    stage.insertAdjacentElement("afterend", chartNote);
                }
                bindChart();
            }
        }

        function animateTokens(step) {
            var svg = stage.querySelector("svg");
            if (!svg) return;
            var tokens = svg.querySelectorAll(".ccfig-token");
            for (var i = 0; i < tokens.length; i++) {
                (function (token) {
                    var edge = token.getAttribute("data-edge");
                    var path = svg.querySelector('.ccfig-edge-path[data-edge="' + cssEscape(edge) + '"]');
                    if (!path || typeof path.getTotalLength !== "function") return;
                    var total = path.getTotalLength();
                    if (!total) return;
                    var baseX = parseFloat(token.getAttribute("data-x")) || 0;
                    var baseY = parseFloat(token.getAttribute("data-y")) || 0;
                    var started = null;
                    function frame(now) {
                        if (started === null) started = now;
                        var t = Math.min(1, (now - started) / 600);
                        var point = path.getPointAtLength(total * t);
                        token.setAttribute("transform", "translate(" +
                            (point.x - baseX) + "," + (point.y - baseY) + ")");
                        if (t < 1) requestAnimationFrame(frame);
                        else token.classList.add("ccfig-token-out");
                    }
                    requestAnimationFrame(frame);
                })(tokens[i]);
            }
        }

        function cssEscape(value) {
            if (window.CSS && CSS.escape) return CSS.escape(value);
            return String(value).replace(/["\\]/g, "\\$&");
        }

        function clearTimers() {
            if (state.timer) clearTimeout(state.timer);
            if (state.hold) clearTimeout(state.hold);
            state.timer = null;
            state.hold = null;
        }

        function schedule() {
            clearTimers();
            if (!state.playing) return;
            var speed = Number(spec.speed) > 0 ? Number(spec.speed) : 1400;
            state.timer = setTimeout(function () {
                if (!state.playing) return;
                if (state.step < last) {
                    state.step += 1;
                    draw();
                    schedule();
                } else {
                    state.hold = setTimeout(function () {
                        if (!state.playing) return;
                        state.step = 0;
                        draw();
                        schedule();
                    }, 3000);
                }
            }, speed);
        }

        function setStep(value) {
            state.step = clamp(Math.trunc(value), 0, last);
            draw();
        }

        function userTookOver(stopPlayback) {
            state.autoplay = false;
            if (state.observer) {
                state.observer.disconnect();
                state.observer = null;
            }
            if (stopPlayback) {
                state.playing = false;
                clearTimers();
                draw();
            }
        }

        if (controls) {
            controls.addEventListener("click", function (event) {
                var button = event.target.closest("button[data-act]");
                if (!button) return;
                var act = button.getAttribute("data-act");
                if (act === "replay") {
                    userTookOver(true);
                    state.step = 0;
                    state.playing = true;
                    schedule();
                    draw();
                } else if (act === "prev") {
                    userTookOver(true);
                    setStep(state.step - 1);
                } else if (act === "next") {
                    userTookOver(true);
                    setStep(state.step + 1);
                } else if (act === "play") {
                    userTookOver(false);
                    state.playing = !state.playing;
                    if (state.playing) schedule(); else clearTimers();
                    draw();
                }
            });
        }

        fig.addEventListener("keydown", function (event) {
            var tag = event.target && event.target.tagName;
            if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") return;
            if (event.key === "ArrowLeft") {
                userTookOver(true);
                setStep(state.step - 1);
                event.preventDefault();
            } else if (event.key === "ArrowRight") {
                userTookOver(true);
                setStep(state.step + 1);
                event.preventDefault();
            } else if (event.key === " " || event.key === "Spacebar") {
                userTookOver(false);
                state.playing = !state.playing;
                if (state.playing) schedule(); else clearTimers();
                draw();
                event.preventDefault();
            } else if (event.key === "Home") {
                userTookOver(true);
                state.step = 0;
                draw();
                event.preventDefault();
            }
        });

        if (staticFig) {
            draw();
        } else {
            draw();
            if (!REDUCED && "IntersectionObserver" in window) {
                state.observer = new IntersectionObserver(function (entries) {
                    var entry = entries[0];
                    state.visible = entry.intersectionRatio >= 0.4;
                    if (state.visible && state.autoplay && !state.playing) {
                        state.playing = true;
                        schedule();
                        draw();
                    } else if (!state.visible && state.autoplay && state.playing) {
                        state.playing = false;
                        clearTimers();
                        draw();
                    }
                }, { threshold: [0, 0.4, 1] });
                state.observer.observe(fig);
            }
            window.addEventListener("beforeprint", function () {
                if (staticFig) return;
                state.printStep = state.step;
                state.step = last;
                draw();
            });
            window.addEventListener("afterprint", function () {
                if (staticFig || state.printStep === undefined) return;
                state.step = state.printStep;
                draw();
            });
        }

        state.setStep = setStep;
        figures[fig.id] = state;
        fig._ccfig = state;

        function bindChart() {
            var svg = stage.querySelector("svg");
            if (!svg) return;
            var L = layout(spec);
            var tooltip = svg.querySelector(".ccfig-tooltip");
            var guide = svg.querySelector(".ccfig-guide");
            if (!tooltip) return;

            function setTooltip(lines, x, y) {
                var text = tooltip.querySelector(".ccfig-tooltip-text");
                var box = tooltip.querySelector(".ccfig-tooltip-bg");
                while (text.firstChild) text.removeChild(text.firstChild);
                var width = 0;
                for (var i = 0; i < lines.length; i++) {
                    var span = document.createElementNS("http://www.w3.org/2000/svg", "tspan");
                    span.setAttribute("x", "6");
                    span.setAttribute("y", String(8 + i * 15));
                    span.textContent = lines[i];
                    text.appendChild(span);
                    width = Math.max(width, textWidth(lines[i], 11, false));
                }
                var h = 10 + lines.length * 15;
                box.setAttribute("width", String(width + 12));
                box.setAttribute("height", String(h));
                text.setAttribute("x", "0");
                text.setAttribute("y", "0");
                var tx = Math.min(L.width - width - 16, x + 12);
                var ty = Math.max(4, y - h - 4);
                tooltip.setAttribute("transform", "translate(" + tx + "," + ty + ")");
                tooltip.classList.add("visible");
            }

            function hide() {
                tooltip.classList.remove("visible");
                if (guide) guide.classList.remove("visible");
            }

            svg.addEventListener("mouseleave", hide);
            var hits = svg.querySelectorAll(".ccfig-hit");
            for (var i = 0; i < hits.length; i++) {
                (function (hit) {
                    hit.addEventListener("mouseenter", function () {
                        if (L.type === "bar") {
                            var bar = L.bars[parseInt(hit.getAttribute("data-bar"), 10)];
                            if (!bar) return;
                            setTooltip([
                                String(L.xValues[bar.index]),
                                L.series[bar.series] + " = " + niceLabel(bar.value)
                            ], bar.x + bar.w / 2, bar.y);
                        } else {
                            var index = parseInt(hit.getAttribute("data-x"), 10);
                            var px = L.xPos(index);
                            if (guide) {
                                guide.setAttribute("x1", String(px));
                                guide.setAttribute("x2", String(px));
                                guide.classList.add("visible");
                            }
                            var lines = [String(L.xValues[index])];
                            for (var s = 0; s < L.series.length; s++) {
                                var point = L.points[index * L.series.length + s];
                                lines.push(L.series[s] + " = " + niceLabel(point.value));
                            }
                            setTooltip(lines, px, L.top + 8);
                        }
                    });
                })(hits[i]);
            }
        }
    }

    function init() {
        var nodes = document.querySelectorAll("figure.ccfig");
        for (var i = 0; i < nodes.length; i++) initFigure(nodes[i]);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
