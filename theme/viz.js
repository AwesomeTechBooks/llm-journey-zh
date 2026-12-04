/* 实测图（viz）的浏览器端渲染。
 *
 * 纯原生 JS：不引入库、不联网。预处理器把视图数据放进
 * <script type="application/json" class="viz-spec">，这里按 kind 画图。
 * 颜色全部走 theme/fig.css 定义、theme/viz.css 沿用的 --ccfig-* 变量。
 */
(function () {
    "use strict";

    if (typeof document === "undefined") return;

    var SVGNS = "http://www.w3.org/2000/svg";
    var REDUCED = typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    var ICONS = {
        replay: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 5V2L7 6l5 4V7a5 5 0 1 1-5 5H5a7 7 0 1 0 7-7z"/></svg>',
        prev: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 5h2v14H6zM19 5l-10 7 10 7z"/></svg>',
        play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 4l13 8-13 8z"/></svg>',
        pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>',
        next: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16 5h2v14h-2zM5 5l10 7-10 7z"/></svg>'
    };

    var instances = [];
    var tooltipRegistry = [];
    var maskPatternSeq = 0;

    /* ------------------------------------------------------------------ *
     * 小工具
     * ------------------------------------------------------------------ */

    function el(tag, cls, text) {
        var node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
    }

    function svgEl(tag, attrs) {
        var node = document.createElementNS(SVGNS, tag);
        if (attrs) {
            for (var key in attrs) {
                if (Object.prototype.hasOwnProperty.call(attrs, key) && attrs[key] !== null) {
                    node.setAttribute(key, String(attrs[key]));
                }
            }
        }
        return node;
    }

    function addSVGText(parent, x, y, text, cls, anchor, extra) {
        var node = svgEl("text", { x: r2(x), y: r2(y), "class": cls || "viz-label" });
        if (anchor) node.setAttribute("text-anchor", anchor);
        if (extra) {
            for (var key in extra) {
                if (Object.prototype.hasOwnProperty.call(extra, key)) {
                    node.setAttribute(key, String(extra[key]));
                }
            }
        }
        node.textContent = String(text);
        parent.appendChild(node);
        return node;
    }

    function addSVGRect(parent, x, y, w, h, cls, attrs) {
        var node = svgEl("rect", {
            x: r2(x), y: r2(y), width: r2(Math.max(0, w)), height: r2(Math.max(0, h)),
            "class": cls
        });
        if (attrs) {
            for (var key in attrs) {
                if (Object.prototype.hasOwnProperty.call(attrs, key)) {
                    node.setAttribute(key, String(attrs[key]));
                }
            }
        }
        parent.appendChild(node);
        return node;
    }

    function addSVGLine(parent, x1, y1, x2, y2, cls, attrs) {
        var node = svgEl("line", {
            x1: r2(x1), y1: r2(y1), x2: r2(x2), y2: r2(y2), "class": cls
        });
        if (attrs) {
            for (var key in attrs) {
                if (Object.prototype.hasOwnProperty.call(attrs, key)) {
                    node.setAttribute(key, String(attrs[key]));
                }
            }
        }
        parent.appendChild(node);
        return node;
    }

    function clamp(value, lo, hi) {
        return value < lo ? lo : (value > hi ? hi : value);
    }

    function r2(value) {
        return Math.round(value * 100) / 100;
    }

    function fmt(value) {
        if (typeof value !== "number" || !isFinite(value)) return "";
        if (Math.abs(value - Math.round(value)) < 1e-9) return String(Math.round(value));
        return String(Number(value.toPrecision(4)));
    }

    function pct(value) {
        if (typeof value !== "number" || !isFinite(value)) return "";
        var n = value * 100;
        if (n >= 10) return String(Math.round(n)) + "%";
        if (n >= 1) return String(Math.round(n * 10) / 10) + "%";
        if (n > 0 && n < 0.01) return String(Number(n.toPrecision(2))) + "%";
        return String(Math.round(n * 100) / 100) + "%";
    }

    function genPct(value) {
        if (typeof value !== "number" || !isFinite(value)) return "";
        var n = value * 100;
        if (n <= 0) return "0%";
        if (n < 0.1) return "<0.1%";
        if (n < 1) return (Math.round(n * 10) / 10).toFixed(1) + "%";
        if (n >= 100 - 1e-9) return "100%";
        if (n > 99) return Math.min(99.9, Math.round(n * 10) / 10).toFixed(1) + "%";
        if (n >= 10) return String(Math.round(n)) + "%";
        return String(Math.round(n * 10) / 10) + "%";
    }

    var SUPERSCRIPTS = {
        "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴",
        "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹"
    };

    function toSuperscript(n) {
        return String(n).replace(/[-0-9]/g, function (ch) { return SUPERSCRIPTS[ch] || ch; });
    }

    function fmtLogTick(value, percent) {
        var v = Number(value);
        if (!isFinite(v) || v <= 0) return percent ? pct(v) : fmt(v);
        var shown = percent ? v * 100 : v;
        var suffix = percent ? "%" : "";
        if (shown >= 1e4 - 1e-9 || shown <= 1e-3 + 1e-12) {
            var exp = Math.floor(log10(shown) + 1e-9);
            var mant = shown / Math.pow(10, exp);
            if (Math.abs(mant - 1) < 1e-6) return "10" + toSuperscript(exp) + suffix;
            if (Math.abs(mant - Math.round(mant)) < 1e-6) {
                return String(Math.round(mant)) + "×10" + toSuperscript(exp) + suffix;
            }
            return fmt(mant) + "×10" + toSuperscript(exp) + suffix;
        }
        return fmt(shown) + suffix;
    }

    function tickFontSize() {
        return (typeof window !== "undefined" && window.innerWidth <= 520) ? 17 : 10;
    }

    function neededLeftMargin(labels, baseMargin) {
        var fs = tickFontSize();
        var maxW = 0;
        for (var i = 0; i < labels.length; i++) {
            maxW = Math.max(maxW, textWidth(labels[i], fs) * 1.18);
        }
        return Math.max(baseMargin || 58, Math.ceil(maxW) + 16);
    }

    function neededRightMargin(lastLabel, baseMargin) {
        var fs = tickFontSize();
        var halfW = lastLabel ? textWidth(lastLabel, fs) * 1.15 / 2 : 0;
        return Math.max(baseMargin || 22, Math.ceil(halfW) + 6);
    }

    function textWidth(text, fontSize) {
        var width = 0;
        var s = String(text);
        for (var i = 0; i < s.length; i++) {
            var code = s.charCodeAt(i);
            width += code > 0x2e7f ? 1 : 0.6;
        }
        return width * (fontSize || 11);
    }

    function truncate(text, width, fontSize) {
        var s = String(text);
        if (textWidth(s, fontSize) <= width) return s;
        while (s.length > 1 && textWidth(s + "…", fontSize) > width) s = s.slice(0, -1);
        return s + "…";
    }

    function cssVar(node, name) {
        return getComputedStyle(node || document.documentElement).getPropertyValue(name).trim();
    }

    function parseColor(text) {
        var s = String(text || "").trim();
        var m = /^#([0-9a-f]{3})$/i.exec(s);
        if (m) {
            return [parseInt(m[1][0] + m[1][0], 16), parseInt(m[1][1] + m[1][1], 16),
                parseInt(m[1][2] + m[1][2], 16)];
        }
        m = /^#([0-9a-f]{6})$/i.exec(s);
        if (m) {
            return [parseInt(m[1].slice(0, 2), 16), parseInt(m[1].slice(2, 4), 16),
                parseInt(m[1].slice(4, 6), 16)];
        }
        m = /^rgba?\(\s*([\d.]+)\s*[,\s]\s*([\d.]+)\s*[,\s]\s*([\d.]+)/i.exec(s);
        if (m) return [Number(m[1]), Number(m[2]), Number(m[3])];
        m = /^hsla?\(\s*([\d.]+)(?:deg)?\s*[,\s]\s*([\d.]+)%\s*[,\s]\s*([\d.]+)%/i.exec(s);
        if (m) return hslToRgb(Number(m[1]), Number(m[2]), Number(m[3]));
        return [128, 128, 128];
    }

    function hslToRgb(h, s, l) {
        h = ((h % 360) + 360) % 360 / 360;
        s = clamp(s / 100, 0, 1);
        l = clamp(l / 100, 0, 1);
        if (s === 0) return [l * 255, l * 255, l * 255];
        var q = l < 0.5 ? l * (1 + s) : l + s - l * s;
        var p = 2 * l - q;
        function channel(t) {
            if (t < 0) t += 1;
            if (t > 1) t -= 1;
            if (t < 1 / 6) return p + (q - p) * 6 * t;
            if (t < 1 / 2) return q;
            if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
            return p;
        }
        return [channel(h + 1 / 3) * 255, channel(h) * 255, channel(h - 1 / 3) * 255];
    }

    function rgb(color) {
        var c = Array.isArray(color) ? color : parseColor(color);
        return "rgb(" + Math.round(clamp(c[0], 0, 255)) + "," +
            Math.round(clamp(c[1], 0, 255)) + "," + Math.round(clamp(c[2], 0, 255)) + ")";
    }

    function mix(a, b, t) {
        var ca = Array.isArray(a) ? a : parseColor(a);
        var cb = Array.isArray(b) ? b : parseColor(b);
        t = clamp(t, 0, 1);
        return [ca[0] + (cb[0] - ca[0]) * t, ca[1] + (cb[1] - ca[1]) * t,
            ca[2] + (cb[2] - ca[2]) * t];
    }

    function luminance(color) {
        var c = Array.isArray(color) ? color : parseColor(color);
        var out = [];
        for (var i = 0; i < 3; i++) {
            var v = c[i] / 255;
            out.push(v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4));
        }
        return 0.2126 * out[0] + 0.7152 * out[1] + 0.0722 * out[2];
    }

    function readableOn(color) {
        return luminance(color) > 0.48 ? "#0b0b0b" : "#ffffff";
    }

    function palette(node) {
        var colors = [];
        for (var i = 1; i <= 8; i++) colors.push(parseColor(cssVar(node, "--ccfig-c" + i)));
        return {
            colors: colors,
            text: parseColor(cssVar(node, "--ccfig-text")),
            muted: parseColor(cssVar(node, "--ccfig-muted")),
            weak: parseColor(cssVar(node, "--ccfig-weak")),
            bg: parseColor(cssVar(node, "--ccfig-bg")),
            box: parseColor(cssVar(node, "--ccfig-box")),
            row: parseColor(cssVar(node, "--ccfig-row")),
            grid: parseColor(cssVar(node, "--ccfig-grid")),
            line: parseColor(cssVar(node, "--ccfig-line"))
        };
    }

    function colorClass(index) {
        return "viz-c" + ((index % 8) + 1);
    }

    function cssColor(index) {
        return "var(--ccfig-c" + ((index % 8) + 1) + ")";
    }

    function categoryColor(pal, index) {
        var base = pal.colors[index % 8];
        if (index < 8) return base;
        var factor = index % 2 ? 0.28 : -0.22;
        return mix(base, factor > 0 ? [255, 255, 255] : [0, 0, 0], Math.abs(factor));
    }

    function extent(values) {
        var lo = Infinity, hi = -Infinity;
        for (var i = 0; i < values.length; i++) {
            var value = Number(values[i]);
            if (!isFinite(value)) continue;
            if (value < lo) lo = value;
            if (value > hi) hi = value;
        }
        if (!isFinite(lo)) { lo = 0; hi = 1; }
        if (lo === hi) {
            var pad = Math.abs(lo) || 1;
            lo -= pad * 0.5;
            hi += pad * 0.5;
        }
        return [lo, hi];
    }

    function rawExtent(values) {
        var lo = Infinity, hi = -Infinity;
        for (var i = 0; i < values.length; i++) {
            var value = Number(values[i]);
            if (!isFinite(value)) continue;
            if (value < lo) lo = value;
            if (value > hi) hi = value;
        }
        if (!isFinite(lo)) return [0, 1];
        return [lo, hi];
    }

    function cleanNumber(value, step) {
        if (Math.abs(value) < (step || 1) * 1e-9) return 0;
        return Number(value.toPrecision(12));
    }

    function niceStep(span, count) {
        if (!(span > 0) || !isFinite(span)) span = 1;
        var raw = span / Math.max(1, count);
        var power = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
        var error = raw / power;
        var factor = error >= 7.5 ? 10 : error >= 3.5 ? 5 : error >= 1.5 ? 2 : 1;
        return factor * power;
    }

    /* 线性纵轴的留白范围：没有显式给 min/max 时，扩到包住数据的“整”刻度之外，
     * 避免曲线贴边或柱顶碰框；pinZeroLo/pinZeroHi 保持柱状图与直方图的 0 基线。 */
    function niceLinearDomain(lo, hi, opts) {
        opts = opts || {};
        var hasMin = typeof opts.min === "number" && isFinite(opts.min);
        var hasMax = typeof opts.max === "number" && isFinite(opts.max);
        var pinZeroLo = !!opts.pinZeroLo;
        var pinZeroHi = !!opts.pinZeroHi;
        var count = opts.count || 5;
        var dataLo = isFinite(lo) ? lo : 0;
        var dataHi = isFinite(hi) ? hi : 1;
        var dlo = hasMin ? opts.min : (pinZeroLo ? Math.min(0, dataLo) : dataLo);
        var dhi = hasMax ? opts.max : (pinZeroHi ? Math.max(0, dataHi) : dataHi);
        if (dlo === dhi) {
            if (pinZeroLo && !hasMin && dlo >= 0) {
                if (dataLo === 0 && dataHi === 0 && !hasMax) return [0, 1];
                dhi = dlo + (Math.abs(dlo) || 1);
            } else {
                var pad = (Math.abs(dlo) || 1) * 0.5;
                if (!hasMin) dlo -= pad;
                if (!hasMax) dhi += pad;
                if (dlo === dhi) dhi = dlo + 1;
            }
        }
        var fixLo = hasMin || (pinZeroLo && dataLo >= 0);
        var fixHi = hasMax || (pinZeroHi && dataHi <= 0);
        function expand(step) {
            var low = dlo;
            var high = dhi;
            if (!fixLo) {
                low = Math.floor(dlo / step + 1e-9) * step;
                if (dlo - low < 0.15 * step) low -= step;
            }
            if (!fixHi) {
                high = Math.ceil(dhi / step - 1e-9) * step;
                if (high - dhi < 0.15 * step) high += step;
            }
            if (low >= high) high = low + step;
            return [cleanNumber(low, step), cleanNumber(high, step)];
        }
        var step = niceStep(dhi - dlo, count);
        var dom = expand(step);
        var step2 = niceStep(dom[1] - dom[0], count);
        if (step2 > step * (1 + 1e-9)) dom = expand(step2);
        return dom;
    }

    function linearTicks(lo, hi, count) {
        var step = niceStep(hi - lo, count || 5);
        var start = Math.ceil((lo - step * 1e-9) / step) * step;
        var out = [];
        for (var value = start; value <= hi + step * 1e-9 && out.length < 30; value += step) {
            out.push(cleanNumber(value, step));
        }
        if (!out.length) out.push(lo, hi);
        return out;
    }

    function log10(value) {
        return Math.log(value) / Math.LN10;
    }

    /* 对数轴的范围取 10 的整次幂：数据最小 0.0107 时下界 0.01，
     * 最大 8.7 时上界 10，点不会贴在坐标轴上。 */
    function logDomain(lo, hi) {
        lo = Math.max(Number(lo), 1e-12);
        hi = Math.max(Number(hi), lo);
        var low = Math.pow(10, Math.floor(log10(lo) + 1e-9));
        var high = Math.pow(10, Math.ceil(log10(hi) - 1e-9));
        if (!isFinite(low) || low <= 0) low = 1e-12;
        if (!isFinite(high) || high <= low) high = low * 10;
        return [low, high];
    }

    function logTicks(lo, hi, count) {
        var out = [];
        var seen = {};
        function add(value) {
            if (!isFinite(value) || value <= 0) return;
            if (value < lo * (1 - 1e-9) || value > hi * (1 + 1e-9)) return;
            var key = String(value);
            if (seen[key]) return;
            seen[key] = true;
            out.push(value);
        }
        var first = Math.ceil(log10(lo) - 1e-9);
        var last = Math.floor(log10(hi) + 1e-9);
        for (var p = first; p <= last; p++) add(Math.pow(10, p));
        /* 只有一两个 10 的幂时，补上 2 和 5 的倍数（0.2、0.5、2、5……）。 */
        if (out.length < 3) {
            for (var q = Math.floor(log10(lo)) - 1; q <= Math.ceil(log10(hi)) + 1; q++) {
                var base = Math.pow(10, q);
                add(base);
                add(2 * base);
                add(5 * base);
            }
        }
        out.sort(function (a, b) { return a - b; });
        if (out.length < 2) out = [lo, hi];
        return out;
    }

    /* 对数 x 轴的数据点不多时（例如 8、16、32、64、128、256），
     * 直接拿数据里的 x 当刻度。 */
    function dataXTicks(seriesList, domain) {
        var seen = {};
        var out = [];
        for (var s = 0; s < seriesList.length; s++) {
            var xs = seriesList[s].x || [];
            for (var i = 0; i < xs.length; i++) {
                var value = Number(xs[i]);
                if (!isFinite(value) || value <= 0) continue;
                if (value < domain[0] * (1 - 1e-9) || value > domain[1] * (1 + 1e-9)) continue;
                var key = String(value);
                if (seen[key]) continue;
                seen[key] = true;
                out.push(value);
            }
        }
        out.sort(function (a, b) { return a - b; });
        return out.length > 0 && out.length <= 12 ? out : null;
    }

    function xTicksFit(ticks, labels, sx, fs, minGap) {
        if (ticks.length <= 1) return true;
        var gap = minGap === undefined ? 8 : minGap;
        var prevRight = -Infinity;
        for (var i = 0; i < ticks.length; i++) {
            var cx = sx(ticks[i]);
            var halfW = textWidth(labels[i], fs) * 1.2 / 2;
            var left = cx - halfW;
            var right = cx + halfW;
            if (i > 0 && left < prevRight + gap) return false;
            prevRight = right;
        }
        return true;
    }

    /* 对数横轴：数据点 ≤ 12 个且按像素间距放得下时用数据点当刻度，
     * 放不下就退回 10 的幂 / 2、5 倍刻度。 */
    function chooseLogXTicks(seriesList, xd, marginLeft, baseRight, width, fixedRight) {
        var fs = tickFontSize();
        var cand = dataXTicks(seriesList, xd);
        if (cand) {
            var candLabels = cand.map(function (v) { return fmtLogTick(v, false); });
            var rightM = fixedRight ? baseRight :
                neededRightMargin(candLabels[candLabels.length - 1], baseRight);
            var plotW = width - marginLeft - rightM;
            var sx = scaleFn(xd[0], xd[1], marginLeft, marginLeft + plotW, true);
            if (xTicksFit(cand, candLabels, sx, fs, 8)) return cand;
        }
        var ticks = logTicks(xd[0], xd[1], 5);
        var labels = ticks.map(function (v) { return fmtLogTick(v, false); });
        var rightM2 = fixedRight ? baseRight :
            neededRightMargin(labels[labels.length - 1], baseRight);
        var plotW2 = width - marginLeft - rightM2;
        var sx2 = scaleFn(xd[0], xd[1], marginLeft, marginLeft + plotW2, true);
        if (!xTicksFit(ticks, labels, sx2, fs, 6) && ticks.length > 3) {
            for (var step = 2; step <= 4; step++) {
                var thinned = [];
                for (var i = 0; i < ticks.length; i += step) thinned.push(ticks[i]);
                if (thinned.length >= 3) {
                    var tLabels = thinned.map(function (v) { return fmtLogTick(v, false); });
                    if (xTicksFit(thinned, tLabels, sx2, fs, 6)) return thinned;
                }
            }
        }
        return ticks;
    }

    function scaleFn(lo, hi, pxLo, pxHi, log) {
        if (log) {
            var l0 = Math.log(Math.max(lo, 1e-12));
            var l1 = Math.log(Math.max(hi, 1e-12));
            if (l1 === l0) l1 = l0 + 1;
            return function (value) {
                var v = value <= 0 ? l0 : Math.log(value);
                return pxLo + (v - l0) / (l1 - l0) * (pxHi - pxLo);
            };
        }
        var span = hi - lo || 1;
        return function (value) {
            return pxLo + (value - lo) / span * (pxHi - pxLo);
        };
    }

    function makeTooltip(fig) {
        var node = el("div", "viz-tooltip");
        node.setAttribute("role", "tooltip");
        node.setAttribute("aria-hidden", "true");
        fig.appendChild(node);
        var tip = {
            node: node,
            onHide: null,
            hide: function () {
                node.classList.remove("visible");
                node.setAttribute("aria-hidden", "true");
                if (tip.onHide) {
                    try { tip.onHide(); } catch (err) { /* 忽略 */ }
                }
            }
        };
        tooltipRegistry.push(tip);
        return tip;
    }

    function overlapArea(a, b) {
        var w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
        var h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
        return w > 0 && h > 0 ? w * h : 0;
    }

    function clientRect(node) {
        return node.getBoundingClientRect();
    }

    function showTooltip(tip, lines, anchor, forbidden) {
        var node = tip.node;
        node.innerHTML = "";
        for (var i = 0; i < lines.length; i++) {
            var line = el("div", "viz-tooltip-line");
            if (lines[i] && typeof lines[i] === "object" && lines[i].html) {
                line.innerHTML = lines[i].html;
            } else {
                line.textContent = String(lines[i]);
            }
            node.appendChild(line);
        }
        node.style.visibility = "hidden";
        node.style.left = "0px";
        node.style.top = "0px";
        node.style.maxWidth = "";
        node.classList.add("visible");

        var vw = window.innerWidth || document.documentElement.clientWidth;
        var vh = window.innerHeight || document.documentElement.clientHeight;
        var edge = 4;
        var gap = 8;
        var minGap = 6;
        var a = anchor;
        var aKeepOut = {
            left: a.left - minGap,
            right: a.right + minGap,
            top: a.top - minGap,
            bottom: a.bottom + minGap
        };
        var extraBlocked = [];
        if (forbidden) {
            for (var f = 0; f < forbidden.length; f++) {
                if (forbidden[f]) extraBlocked.push(forbidden[f]);
            }
        }
        var narrowViewport = vw <= 520;

        function evaluate(maxW) {
            node.style.maxWidth = maxW ? (Math.floor(maxW) + "px") : "";
            var tw = node.offsetWidth;
            var th = node.offsetHeight;
            var cx = a.left + (a.right - a.left - tw) / 2;
            var cy = a.top + (a.bottom - a.top - th) / 2;
            var above = { x: cx, y: a.top - th - gap };
            var below = { x: cx, y: a.bottom + gap };
            var right = { x: a.right + gap, y: cy };
            var left = { x: a.left - tw - gap, y: cy };
            var rightTop = { x: a.right + gap, y: a.top };
            var leftTop = { x: a.left - tw - gap, y: a.top };
            var rightBot = { x: a.right + gap, y: a.bottom - th };
            var leftBot = { x: a.left - tw - gap, y: a.bottom - th };
            /* 窄屏横向空间紧，优先放点的上方或下方；宽屏优先放左右，放不下再换上下。 */
            var candidates = narrowViewport ?
                [above, below, right, left, rightTop, leftTop, rightBot, leftBot] :
                [right, left, above, below, rightTop, leftTop, rightBot, leftBot];
            var clean = null;
            var noAnchor = null;
            var fallback = null;
            for (var c = 0; c < candidates.length; c++) {
                var pos = {
                    x: clamp(candidates[c].x, edge, Math.max(edge, vw - tw - edge)),
                    y: clamp(candidates[c].y, edge, Math.max(edge, vh - th - edge))
                };
                var rect = { left: pos.x, top: pos.y, right: pos.x + tw, bottom: pos.y + th };
                if (rect.left < 2 || rect.top < 2 || rect.right > vw - 2 || rect.bottom > vh - 2) {
                    continue;
                }
                var anchorHit = overlapArea(rect, a);
                var keepOutHit = overlapArea(rect, aKeepOut);
                var extraHit = 0;
                for (var b = 0; b < extraBlocked.length; b++) {
                    extraHit += overlapArea(rect, extraBlocked[b]);
                }
                if (keepOutHit === 0 && extraHit === 0) {
                    clean = { pos: pos, maxW: maxW };
                    break;
                }
                if (anchorHit === 0) {
                    var score = keepOutHit * 4 + extraHit;
                    if (!noAnchor || score < noAnchor.score) {
                        noAnchor = { pos: pos, maxW: maxW, score: score };
                    }
                } else {
                    var bad = anchorHit * 100 + keepOutHit * 4 + extraHit;
                    if (!fallback || bad < fallback.bad) {
                        fallback = { pos: pos, maxW: maxW, bad: bad };
                    }
                }
            }
            return { clean: clean, noAnchor: noAnchor, fallback: fallback, tw: tw, th: th };
        }

        var first = evaluate(0);
        var chosen = first.clean;
        var bestNoAnchor = first.noAnchor;
        var bestFallback = first.fallback;
        if (!chosen) {
            /* 四个方向自然宽度都放不下时，收窄提示框让文字换行再试。 */
            var minW = Math.min(100, Math.max(60, vw - edge * 2));
            var rightSpace = vw - edge - (a.right + gap);
            var leftSpace = (a.left - gap) - edge;
            var rawWidths = [
                rightSpace,
                leftSpace,
                Math.floor(vw * 0.65),
                Math.floor(vw * 0.5),
                120
            ];
            var widths = [];
            for (var wi = 0; wi < rawWidths.length; wi++) {
                var w = Math.floor(rawWidths[wi]);
                if (w >= minW && w < first.tw - 2 && widths.indexOf(w) < 0) {
                    widths.push(w);
                }
            }
            widths.sort(function (x, y) { return y - x; });
            for (var wt = 0; wt < widths.length; wt++) {
                var res = evaluate(widths[wt]);
                if (res.clean) { chosen = res.clean; break; }
                if (res.noAnchor && (!bestNoAnchor || res.noAnchor.score < bestNoAnchor.score)) {
                    bestNoAnchor = res.noAnchor;
                }
                if (res.fallback && (!bestFallback || res.fallback.bad < bestFallback.bad)) {
                    bestFallback = res.fallback;
                }
            }
        }
        var finalChoice = chosen || bestNoAnchor || bestFallback || { pos: { x: edge, y: edge }, maxW: 0 };
        node.style.maxWidth = finalChoice.maxW ? (Math.floor(finalChoice.maxW) + "px") : "";
        node.style.left = Math.round(finalChoice.pos.x) + "px";
        node.style.top = Math.round(finalChoice.pos.y) + "px";
        node.style.visibility = "visible";
        node.setAttribute("aria-hidden", "false");
    }

    function hideAllTooltips() {
        for (var i = 0; i < tooltipRegistry.length; i++) tooltipRegistry[i].hide();
    }

    function watchVisibility(fig, callback) {
        if (REDUCED || typeof IntersectionObserver !== "function") return null;
        var observer = new IntersectionObserver(function (entries) {
            var entry = entries[0];
            callback(!!entry && entry.intersectionRatio >= 0.35);
        }, { threshold: [0, 0.35, 1] });
        observer.observe(fig);
        return observer;
    }

    function clearHoverClasses(stage) {
        var nodes = stage.querySelectorAll(".viz-hl");
        for (var i = 0; i < nodes.length; i++) nodes[i].classList.remove("viz-hl");
    }

    function highlightLabels(stage, row, col) {
        clearHoverClasses(stage);
        var classes = [".viz-row-label", ".viz-col-label"];
        for (var c = 0; c < classes.length; c++) {
            var nodes = stage.querySelectorAll(classes[c]);
            for (var i = 0; i < nodes.length; i++) {
                var value = classes[c] === ".viz-row-label" ?
                    nodes[i].getAttribute("data-row") : nodes[i].getAttribute("data-col");
                if ((classes[c] === ".viz-row-label" && String(value) === String(row)) ||
                    (classes[c] === ".viz-col-label" && String(value) === String(col))) {
                    nodes[i].classList.add("viz-hl");
                }
            }
        }
    }

    function highlightRow(stage, row) {
        clearHoverClasses(stage);
        var labels = stage.querySelectorAll('.viz-row-label[data-row="' + row + '"]');
        for (var i = 0; i < labels.length; i++) labels[i].classList.add("viz-hl");
        var cells = stage.querySelectorAll('.viz-cell[data-row="' + row + '"]');
        for (var j = 0; j < cells.length; j++) cells[j].classList.add("viz-hl");
    }

    function makeControls(afterNode, opts) {
        var controls = el("div", "viz-controls");
        controls.setAttribute("role", "group");
        controls.setAttribute("aria-label", opts && opts.label ? opts.label : "图播放控制");
        var buttons = {};
        function button(act, label, html) {
            var b = el("button", "viz-btn");
            b.type = "button";
            b.setAttribute("data-act", act);
            b.setAttribute("aria-label", label);
            b.title = label;
            b.innerHTML = html;
            controls.appendChild(b);
            buttons[act] = b;
            return b;
        }
        if (!opts || opts.replay !== false) button("replay", "重播", ICONS.replay);
        button("prev", "上一步", ICONS.prev);
        button("play", "播放", ICONS.play);
        button("next", "下一步", ICONS.next);
        var counter = el("span", "viz-counter");
        counter.setAttribute("aria-live", "polite");
        controls.appendChild(counter);
        afterNode.insertAdjacentElement("afterend", controls);
        return { controls: controls, buttons: buttons, counter: counter };
    }

    function setPlayButton(buttons, playing) {
        var button = buttons.play;
        if (!button) return;
        button.setAttribute("aria-label", playing ? "暂停" : "播放");
        button.title = playing ? "暂停" : "播放";
        button.innerHTML = playing ? ICONS.pause : ICONS.play;
    }

    function installKeyboard(fig, instance) {
        fig.addEventListener("keydown", function (event) {
            var tag = event.target && event.target.tagName;
            if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON") {
                if (event.key === "ArrowLeft" || event.key === "ArrowRight" || event.key === " ") {
                    event.stopPropagation();
                }
                return;
            }
            if (event.key === "ArrowLeft" || event.key === "ArrowRight" ||
                event.key === " " || event.key === "Spacebar" || event.key === "Home") {
                event.preventDefault();
                event.stopPropagation();
                if (instance && instance.key) instance.key(event.key);
            }
        });
    }

    function bindSvgTouch(stage, tip, selector, showFn) {
        stage.addEventListener("click", function (event) {
            var target = event.target && event.target.closest ? event.target.closest(selector) : null;
            if (!target) return;
            event.stopPropagation();
            showFn(target);
        });
    }

    function commonData(fig, state) {
        if (state.step !== undefined) fig.setAttribute("data-step", String(state.step));
        if (state.sample !== undefined) fig.setAttribute("data-sample", String(state.sample));
        if (state.slice !== undefined) fig.setAttribute("data-slice", String(state.slice));
    }

    /* 颜色刻度：右侧竖条，窄屏时是下方横条；两端写 range 的最小/最大值，
     * diverging 时中间再写 0。 */
    function makeHeatColorbar(range, diverging, pal, vertical, barLength) {
        var lo = Number(range[0]);
        var hi = Number(range[1]);
        var wrap = el("div", "viz-colorbar " +
            (vertical ? "viz-colorbar-v" : "viz-colorbar-h"));
        var bar = el("div", "viz-colorbar-bar");
        var stops = [];
        for (var i = 0; i <= 10; i++) {
            var t = i / 10;
            var value = lo + (hi - lo) * t;
            stops.push(rgb(heatFill(value, [lo, hi], diverging, pal)) +
                " " + Math.round(t * 100) + "%");
        }
        bar.style.background = "linear-gradient(" + (vertical ? "to top" : "to right") +
            ", " + stops.join(", ") + ")";
        var labels = el("div", "viz-colorbar-labels");
        var length = vertical ?
            Math.max(96, Math.min(240, Number(barLength) || 120)) :
            Math.max(120, Math.min(320, Number(barLength) || 240));
        if (vertical) {
            bar.style.height = length + "px";
            labels.style.height = length + "px";
            labels.appendChild(el("span", "viz-colorbar-label", fmt(hi)));
            if (diverging) labels.appendChild(el("span", "viz-colorbar-label", "0"));
            labels.appendChild(el("span", "viz-colorbar-label", fmt(lo)));
        } else {
            bar.style.width = length + "px";
            bar.style.height = "12px";
            labels.style.width = length + "px";
            labels.appendChild(el("span", "viz-colorbar-label", fmt(lo)));
            if (diverging) labels.appendChild(el("span", "viz-colorbar-label", "0"));
            labels.appendChild(el("span", "viz-colorbar-label", fmt(hi)));
        }
        wrap.setAttribute("data-min", String(lo));
        wrap.setAttribute("data-max", String(hi));
        wrap.appendChild(bar);
        wrap.appendChild(labels);
        return wrap;
    }

    /* ------------------------------------------------------------------ *
     * heat
     * ------------------------------------------------------------------ */

    function initHeat(fig, stage, view) {
        var tip = makeTooltip(fig);
        var samples = view.samples || [];
        var slices = view.slices || null;
        var play = !!view.play;
        var state = { sample: 0, slice: 0, step: 0, playing: false, autoplay: !REDUCED && play,
            timer: null, observer: null, sampleData: samples[0] };
        var range = heatRange(view);
        var controls = null;
        var toolbar = el("div", "viz-toolbar");
        var sampleRow = el("div", "viz-buttons viz-samples");
        var sliceRow = null;
        fig.insertBefore(toolbar, stage);
        toolbar.appendChild(sampleRow);
        if (slices) {
            sliceRow = el("div", "viz-buttons viz-slices");
            toolbar.appendChild(sliceRow);
        }

        function buildButtons() {
            sampleRow.innerHTML = "";
            if (view.samplesLabel) {
                sampleRow.appendChild(el("span", "viz-row-label-text", view.samplesLabel));
            }
            for (var i = 0; i < samples.length; i++) {
                (function (index) {
                    var b = el("button", "viz-chip viz-sample", samples[index].name);
                    b.type = "button";
                    b.setAttribute("data-index", String(index));
                    b.setAttribute("aria-pressed", index === state.sample ? "true" : "false");
                    b.addEventListener("click", function () {
                        if (state.sample === index) return;
                        state.sample = index;
                        state.autoplay = false;
                        stopPlaying();
                        state.step = play ? 0 : rowsOf().length - 1;
                        buildButtons();
                        draw();
                    });
                    sampleRow.appendChild(b);
                })(i);
            }
            if (sliceRow) {
                sliceRow.innerHTML = "";
                sliceRow.appendChild(el("span", "viz-row-label-text",
                    view.slicesLabel || "切片"));
                for (var j = 0; j < slices.length; j++) {
                    (function (index) {
                        var b = el("button", "viz-chip viz-slice", slices[index]);
                        b.type = "button";
                        b.setAttribute("data-index", String(index));
                        b.setAttribute("aria-pressed", index === state.slice ? "true" : "false");
                        b.addEventListener("click", function () {
                            if (state.slice === index) return;
                            state.slice = index;
                            state.autoplay = false;
                            stopPlaying();
                            state.step = play ? 0 : rowsOf().length - 1;
                            buildButtons();
                            draw();
                        });
                        sliceRow.appendChild(b);
                    })(j);
                }
            }
        }

        function rowsOf() {
            return (samples[state.sample] && samples[state.sample].rows) || [];
        }

        function valuesNow() {
            var sample = samples[state.sample];
            if (!sample) return [];
            return slices ? sample.values[state.slice] : sample.values;
        }

        function stopPlaying() {
            state.playing = false;
            if (state.timer) clearTimeout(state.timer);
            state.timer = null;
            setPlayButton(controls ? controls.buttons : {}, false);
        }

        function schedule() {
            if (state.timer) clearTimeout(state.timer);
            state.timer = null;
            if (!state.playing) return;
            state.timer = setTimeout(function () {
                if (!state.playing) return;
                if (state.step < rowsOf().length - 1) {
                    state.step += 1;
                    draw();
                    schedule();
                } else {
                    stopPlaying();
                    updateCounter();
                }
            }, 900);
        }

        function setStep(value) {
            state.step = clamp(Math.trunc(value), 0, Math.max(0, rowsOf().length - 1));
            draw();
        }

        function updateCounter() {
            if (!controls) return;
            controls.counter.textContent = (state.step + 1) + " / " + rowsOf().length;
        }

        function draw() {
            var sample = samples[state.sample];
            var rows = sample.rows || [];
            var cols = sample.cols || [];
            var values = valuesNow();
            var pal = palette(fig);
            commonData(fig, state);
            var visibleRows = play ? Math.min(rows.length, state.step + 1) : rows.length;
            var available = stage.clientWidth || fig.clientWidth || window.innerWidth || 0;
            var margin = 8;
            var defaultCell = cols.length > 48 ? 11 : cols.length > 32 ? 13 : cols.length > 24 ? 15 :
                (cols.length <= 8 ? 34 : 24);
            var cell = defaultCell;
            var labelFont = cell >= 24 ? 14 : 11;
            var maxRowLabelW = available > 0 ?
                Math.min(120, Math.max(48, Math.floor(available * 0.36))) : 120;
            function measureRowLabelW(fontSize, minW, pad) {
                var w = minW;
                for (var rl = 0; rl < rows.length; rl++) {
                    w = Math.max(w, Math.min(maxRowLabelW, textWidth(rows[rl], fontSize) + pad));
                }
                return Math.ceil(w);
            }
            var rowLabelW = measureRowLabelW(labelFont, 28, 10);
            if (available > 0 && margin * 2 + rowLabelW + cols.length * cell > available) {
                /* 宽热力图在窄屏下按容器宽度和对应字号的行标签宽一起算格子宽（最小 4 px），
                 * 保证放得下时不撑出横向滚动；缩到 4 px 还放不下时再交给容器横向滚动。 */
                var tiers = [
                    { font: 14, minCell: 24, minW: 28, pad: 10 },
                    { font: 11, minCell: 10, minW: 24, pad: 8 },
                    { font: 9, minCell: 4, minW: 20, pad: 6 }
                ];
                var fitted = false;
                for (var ti = 0; ti < tiers.length; ti++) {
                    var tier = tiers[ti];
                    var twRow = measureRowLabelW(tier.font, tier.minW, tier.pad);
                    var fitCell = Math.floor((available - margin * 2 - twRow) /
                        Math.max(1, cols.length));
                    if (fitCell >= tier.minCell) {
                        labelFont = tier.font;
                        rowLabelW = twRow;
                        cell = Math.min(defaultCell, fitCell);
                        fitted = true;
                        break;
                    }
                }
                if (!fitted) {
                    var lastTier = tiers[tiers.length - 1];
                    labelFont = lastTier.font;
                    rowLabelW = measureRowLabelW(lastTier.font, lastTier.minW, lastTier.pad);
                    cell = 4;
                }
            }
            var maxColW = 0;
            for (var cw = 0; cw < cols.length; cw++) {
                maxColW = Math.max(maxColW, textWidth(cols[cw], labelFont));
            }
            /* 列标签比格子宽时改竖排（-90°），绝不截断成省略号。 */
            var rotateCols = maxColW > cell - 2;
            var colFont = rotateCols ? Math.min(labelFont, cell < 14 ? 9 : 11) : labelFont;
            var maxRotatedColW = 0;
            if (rotateCols) {
                for (var rcw = 0; rcw < cols.length; rcw++) {
                    maxRotatedColW = Math.max(maxRotatedColW, textWidth(cols[rcw], colFont) * 1.18);
                }
            }
            var top = rotateCols ?
                Math.max(30, Math.ceil(maxRotatedColW) + 16) :
                Math.max(labelFont >= 11 ? 30 : 24, labelFont + 16);
            var left = margin + rowLabelW;
            var gridW = cols.length * cell;
            var gridH = rows.length * cell;
            var width = margin * 2 + rowLabelW + gridW;
            var height = top + gridH + margin + 16;
            var root = svgEl("svg", {
                viewBox: "0 0 " + r2(width) + " " + r2(height),
                "class": "viz-svg viz-svg-fixed",
                role: "img",
                "aria-label": (view.title || "") + "（" + sample.name + "）",
                "data-col-rotated": rotateCols ? "1" : "0"
            });
            root.style.width = Math.round(width) + "px";
            root.style.height = Math.round(height) + "px";

            var causalMask = isCausalMatrix(view, rows, cols, values, range);
            var maskPatId = null;
            if (causalMask) {
                maskPatId = "viz-mask-" + (++maskPatternSeq);
                var defs = svgEl("defs");
                var pat = svgEl("pattern", {
                    id: maskPatId, width: 6, height: 6,
                    patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"
                });
                pat.appendChild(svgEl("rect", { width: 6, height: 6, fill: "var(--ccfig-bg)" }));
                pat.appendChild(svgEl("line", {
                    x1: 0, y1: 0, x2: 0, y2: 6,
                    stroke: "var(--ccfig-weak)", "stroke-width": 1.1, "stroke-opacity": 0.34
                }));
                defs.appendChild(pat);
                root.appendChild(defs);
            }

            var minColSpacing = rotateCols ? (Math.ceil(colFont * 1.55) + 2) : (maxColW + 4);
            var labelEvery = Math.max(1, Math.ceil(minColSpacing / cell));
            var lastColDrawn = -1;
            for (var c = 0; c < cols.length; c++) {
                var isLastCol = c === cols.length - 1;
                if (c % labelEvery !== 0 && !isLastCol) continue;
                if (isLastCol && lastColDrawn >= 0 && (c - lastColDrawn) * cell < minColSpacing) continue;
                lastColDrawn = c;
                var colText = String(cols[c]);
                var colX = left + c * cell + cell / 2;
                if (rotateCols) {
                    var colY = top - 6;
                    var tx = colX + colFont * 0.35;
                    var colNode = addSVGText(root, tx, colY, colText,
                        "viz-label viz-col-label", "start",
                        { "data-col": c, "font-size": colFont, "data-rotated": "1" });
                    colNode.setAttribute("transform", "rotate(-90 " + r2(tx) + " " + r2(colY) + ")");
                } else {
                    var colAnchor = "middle";
                    var halfColW = textWidth(colText, colFont) / 2;
                    if (colX + halfColW > width - 1) {
                        colX = width - 1;
                        colAnchor = "end";
                    } else if (colX - halfColW < 1) {
                        colX = 1;
                        colAnchor = "start";
                    }
                    addSVGText(root, colX, top - 10, colText,
                        "viz-label viz-col-label", colAnchor,
                        { "data-col": c, "font-size": colFont, "data-rotated": "0" });
                }
            }
            var rowLabelEvery = (!play && cell < 10) ? Math.ceil((labelFont + 2) / cell) : 1;
            var lastRowDrawn = -1;
            for (var r = 0; r < rows.length; r++) {
                var isLastRow = r === rows.length - 1;
                if (rowLabelEvery > 1 && r % rowLabelEvery !== 0 && !isLastRow) continue;
                if (rowLabelEvery > 1 && isLastRow && lastRowDrawn >= 0 &&
                    (r - lastRowDrawn) * cell < labelFont + 2) continue;
                lastRowDrawn = r;
                var pendingRow = play && r >= visibleRows;
                addSVGText(root, left - 6, top + r * cell + cell / 2 + labelFont * 0.35,
                    truncate(rows[r], rowLabelW - 8, labelFont),
                    "viz-label viz-row-label" + (pendingRow ? " viz-pending" : ""), "end",
                    { "data-row": r, "font-size": labelFont,
                      "data-pending": pendingRow ? "1" : "0" });
            }
            var cellGap = cell >= 8 ? 0.6 : 0;
            for (var row = 0; row < rows.length; row++) {
                var pending = play && row >= visibleRows;
                for (var col = 0; col < cols.length; col++) {
                    var value = Number(values[row] && values[row][col]);
                    var masked = causalMask && col > row;
                    var cellCls = "viz-cell" + (pending ? " viz-pending" : "") + (masked ? " viz-masked" : "");
                    var cellNode = addSVGRect(root, left + col * cell, top + row * cell,
                        cell - cellGap, cell - cellGap, cellCls, {
                            "data-row": row, "data-col": col,
                            "data-value": fmt(value),
                            "data-sample": state.sample,
                            "data-slice": slices ? state.slice : 0,
                            "data-pending": pending ? "1" : "0",
                            "data-masked": masked ? "1" : "0"
                        });
                    if (!pending) {
                        cellNode.style.fill = masked ?
                            ("url(#" + maskPatId + ")") :
                            heatFill(value, range, !!view.diverging, pal);
                    }
                }
            }
            addSVGText(root, margin, height - 6,
                (view.rowLabel || "行") + " ↓ / " + (view.colLabel || "列") + " →",
                "viz-axis-title", "start", { "font-size": 9.5 });

            var narrow = window.innerWidth <= 560 ||
                (available > 0 && width + 92 > available);
            var layout = el("div", "viz-heat-layout" + (narrow ? " viz-heat-narrow" : ""));
            var main = el("div", "viz-heat-main");
            main.appendChild(root);
            layout.appendChild(main);
            var barLen = narrow ?
                Math.min(gridW, available > 0 ? Math.max(120, available - 16) : gridW) :
                gridH;
            layout.appendChild(makeHeatColorbar(range, !!view.diverging, pal, !narrow, barLen));
            stage.innerHTML = "";
            stage.appendChild(layout);
            updateCounter();
        }

        function heatMouse(event, node) {
            if (node.classList && node.classList.contains("viz-pending")) return;
            var row = Number(node.getAttribute("data-row"));
            var col = Number(node.getAttribute("data-col"));
            var sample = samples[state.sample];
            var value = valuesNow()[row][col];
            highlightLabels(stage, row, col);
            var forbidden = [];
            var rowLabel = stage.querySelector('.viz-row-label[data-row="' + row + '"]');
            var colLabel = stage.querySelector('.viz-col-label[data-col="' + col + '"]');
            if (rowLabel) forbidden.push(clientRect(rowLabel));
            if (colLabel) forbidden.push(clientRect(colLabel));
            var masked = node.getAttribute("data-masked") === "1";
            showTooltip(tip, [
                sample.rows[row] + " ← " + sample.cols[col] + "：" + fmt(value) +
                    (masked ? "（掩码）" : "")
            ], clientRect(node), forbidden);
            tip.onHide = function () { clearHoverClasses(stage); };
        }

        stage.addEventListener("mouseover", function (event) {
            var target = event.target && event.target.closest ? event.target.closest(".viz-cell") : null;
            if (target) {
                if (!target.classList.contains("viz-pending")) heatMouse(event, target);
                return;
            }
            var label = event.target && event.target.closest ? event.target.closest(".viz-row-label") : null;
            if (label && !label.classList.contains("viz-pending")) {
                highlightRow(stage, label.getAttribute("data-row"));
            }
        });
        stage.addEventListener("mouseout", function (event) {
            var target = event.target && event.target.closest ? event.target.closest(".viz-cell, .viz-row-label") : null;
            if (!target) return;
            var to = event.relatedTarget;
            if (to && target.contains && target.contains(to)) return;
            tip.hide();
            clearHoverClasses(stage);
        });
        stage.addEventListener("mouseleave", function () { tip.hide(); clearHoverClasses(stage); });
        stage.addEventListener("click", function (event) {
            var target = event.target && event.target.closest ? event.target.closest(".viz-cell") : null;
            if (!target) return;
            event.stopPropagation();
            heatMouse(event, target);
        });

        if (play) {
            controls = makeControls(stage, { label: "热力图播放控制" });
            controls.controls.addEventListener("click", function (event) {
                var button = event.target.closest("button[data-act]");
                if (!button) return;
                var act = button.getAttribute("data-act");
                state.autoplay = false;
                if (act === "replay") {
                    stopPlaying();
                    state.step = 0;
                    draw();
                    state.playing = true;
                    setPlayButton(controls.buttons, true);
                    schedule();
                } else if (act === "prev") {
                    stopPlaying();
                    setStep(state.step - 1);
                } else if (act === "next") {
                    stopPlaying();
                    setStep(state.step + 1);
                } else if (act === "play") {
                    state.playing = !state.playing;
                    setPlayButton(controls.buttons, state.playing);
                    if (state.playing) schedule(); else stopPlaying();
                }
            });
        }

        state.step = play ? 0 : rowsOf().length - 1;
        buildButtons();
        draw();

        function key(key) {
            if (!play) return;
            if (key === "ArrowLeft") { state.autoplay = false; stopPlaying(); setStep(state.step - 1); }
            else if (key === "ArrowRight") { state.autoplay = false; stopPlaying(); setStep(state.step + 1); }
            else if (key === "Home") { state.autoplay = false; stopPlaying(); setStep(0); }
            else if (key === " " || key === "Spacebar") {
                state.autoplay = false;
                state.playing = !state.playing;
                setPlayButton(controls ? controls.buttons : {}, state.playing);
                if (state.playing) schedule(); else stopPlaying();
            }
        }

        function startAuto() {
            if (!play || !state.autoplay || state.playing) return;
            state.step = 0;
            draw();
            state.playing = true;
            setPlayButton(controls.buttons, true);
            schedule();
        }

        if (play && controls) {
            state.observer = watchVisibility(fig, function (visible) {
                if (visible) startAuto();
                else if (state.autoplay) { stopPlaying(); }
            });
        }

        return {
            state: state,
            key: key,
            setStep: setStep,
            pause: function () { state.autoplay = false; stopPlaying(); },
            redraw: draw
        };
    }

    function heatRange(view) {
        var values = [];
        var slices = view.slices;
        for (var s = 0; s < view.samples.length; s++) {
            var sample = view.samples[s];
            var planes = slices ? sample.values : [sample.values];
            for (var p = 0; p < planes.length; p++) {
                for (var r = 0; r < planes[p].length; r++) {
                    for (var c = 0; c < planes[p][r].length; c++) values.push(planes[p][r][c]);
                }
            }
        }
        if (Array.isArray(view.range) && view.range.length === 2) {
            return [Number(view.range[0]), Number(view.range[1])];
        }
        return extent(values);
    }

    function isCausalMatrix(view, rows, cols, values, range) {
        if (view.causal === true) return true;
        if (view.causal === false || view.diverging) return false;
        if (rows.length !== cols.length || rows.length < 3) return false;
        for (var i = 0; i < rows.length; i++) {
            if (rows[i] !== cols[i]) return false;
        }
        if (range[0] < 0 || range[1] > 1 + 1e-9) return false;
        var hasLowerPos = false;
        for (var r = 0; r < rows.length; r++) {
            var row = values[r] || [];
            for (var c = 0; c < cols.length; c++) {
                var v = Number(row[c]);
                if (c > r) {
                    if (v !== 0) return false;
                } else if (v > 0) {
                    hasLowerPos = true;
                }
            }
        }
        return hasLowerPos;
    }

    function isDarkPalette(pal) {
        return luminance(pal.bg) < 0.25;
    }

    function heatFill(value, range, diverging, pal) {
        var lo = range[0], hi = range[1];
        var dark = isDarkPalette(pal);
        if (diverging) {
            var bound = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
            var mid = dark ? mix(pal.box, pal.text, 0.12) : pal.box;
            if (value < 0) return rgb(mix(mid, pal.colors[0], Math.min(1, -value / bound)));
            return rgb(mix(mid, pal.colors[1], Math.min(1, value / bound)));
        }
        var span = hi - lo || 1;
        var t = clamp((value - lo) / span, 0, 1);
        if (dark) {
            /* 深色主题下低端抬高到明显区别于背景色的灰蓝，中段走主色，高端提亮。 */
            var low = mix(pal.box, mix(pal.colors[0], [185, 205, 230], 0.55), 0.34);
            var high = mix(pal.colors[0], [220, 240, 255], 0.52);
            if (t <= 0.5) return rgb(mix(low, pal.colors[0], t * 2));
            return rgb(mix(pal.colors[0], high, (t - 0.5) * 2));
        }
        return rgb(mix(pal.box, pal.colors[0], 0.14 + t * 0.86));
    }

    /* 轴的标题横排；有 unit 字段时把单位补进括号。 */
    function axisLabel(axis, fallback) {
        var label = (axis && axis.label) || fallback;
        var unit = axis && axis.unit ? String(axis.unit) : "";
        if (unit && label.indexOf(unit) < 0) label += "（" + unit + "）";
        return label;
    }

    function parseTrainValName(name) {
        var s = String(name || "").trim();
        var m = /^(.+?)(?:[\s·_-]+|[（(])(训练|train)[）)]?$/i.exec(s);
        if (m && m[1].trim()) return { base: m[1].trim(), role: "train" };
        m = /^(.+?)(?:[\s·_-]+|[（(])(验证|val|valid)[）)]?$/i.exec(s);
        if (m && m[1].trim()) return { base: m[1].trim(), role: "val" };
        m = /^(.+?)(训练)$/.exec(s);
        if (m && m[1].trim()) return { base: m[1].trim(), role: "train" };
        m = /^(.+?)(验证)$/.exec(s);
        if (m && m[1].trim()) return { base: m[1].trim(), role: "val" };
        return null;
    }

    /* 训练/验证两两成对时同模型共用一种颜色，训练实线、验证虚线；
     * 系列显式写了 dash 时以 dash 为准。 */
    function curveSeriesStyles(series) {
        var parsed = [];
        var rolesByBase = Object.create(null);
        for (var i = 0; i < series.length; i++) {
            var p = parseTrainValName(series[i].name);
            parsed.push(p);
            if (p) {
                if (!rolesByBase[p.base]) rolesByBase[p.base] = { train: false, val: false };
                rolesByBase[p.base][p.role] = true;
            }
        }
        var baseColor = Object.create(null);
        var nextColor = 0;
        var out = [];
        for (var j = 0; j < series.length; j++) {
            var info = parsed[j];
            var isPair = !!(info && rolesByBase[info.base] &&
                rolesByBase[info.base].train && rolesByBase[info.base].val);
            var colorIdx;
            if (isPair) {
                if (baseColor[info.base] === undefined) baseColor[info.base] = nextColor++;
                colorIdx = baseColor[info.base];
            } else {
                colorIdx = nextColor++;
            }
            var dash = typeof series[j].dash === "boolean" ?
                series[j].dash :
                (isPair && info.role === "val");
            out.push({ colorIndex: colorIdx, dash: dash });
        }
        return out;
    }

    /* ------------------------------------------------------------------ *
     * curve
     * ------------------------------------------------------------------ */

    function initCurve(fig, stage, view) {
        var tip = makeTooltip(fig);
        var series = view.series || [];
        var styles = curveSeriesStyles(series);
        var hidden = [];
        for (var i = 0; i < series.length; i++) hidden.push(false);
        var legend = null;
        var xLog = !!(view.x && view.x.log);
        var yLog = !!(view.y && view.y.log);
        var hoverLayer = null;

        if (view.toggle !== false) {
            legend = el("div", "viz-legend");
            fig.insertBefore(legend, stage);
            buildLegend();
        } else {
            legend = el("div", "viz-legend viz-legend-static");
            fig.insertBefore(legend, stage);
            buildLegend();
        }

        function buildLegend() {
            legend.innerHTML = "";
            for (var j = 0; j < series.length; j++) {
                (function (index) {
                    var node;
                    if (view.toggle === false) {
                        node = el("span", "viz-legend-item");
                    } else {
                        node = el("button", "viz-legend-item");
                        node.type = "button";
                        node.addEventListener("click", function () {
                            hidden[index] = !hidden[index];
                            node.classList.toggle("viz-off", hidden[index]);
                            node.setAttribute("aria-pressed", hidden[index] ? "false" : "true");
                            draw();
                        });
                    }
                    var st = styles[index];
                    var lineSvg = svgEl("svg", {
                        viewBox: "0 0 22 10",
                        width: "22",
                        height: "10",
                        "class": "viz-legend-line",
                        "aria-hidden": "true"
                    });
                    lineSvg.appendChild(svgEl("line", {
                        x1: "1", y1: "5", x2: "21", y2: "5",
                        "class": "viz-line " + colorClass(st.colorIndex) +
                            (st.dash ? " viz-line-dash" : ""),
                        "data-dash": st.dash ? "1" : "0"
                    }));
                    node.appendChild(lineSvg);
                    node.appendChild(el("span", "viz-legend-text", series[index].name));
                    if (view.toggle !== false) {
                        node.setAttribute("aria-pressed", hidden[index] ? "false" : "true");
                        if (hidden[index]) node.classList.add("viz-off");
                    }
                    legend.appendChild(node);
                })(j);
            }
        }

        function xDomain() {
            var values = [];
            for (var s = 0; s < series.length; s++) {
                for (var i = 0; i < series[s].x.length; i++) {
                    var value = Number(series[s].x[i]);
                    if (!xLog || value > 0) values.push(value);
                }
            }
            for (var m = 0; m < (view.marks || []).length; m++) {
                var mark = Number(view.marks[m].x);
                if (!xLog || mark > 0) values.push(mark);
            }
            return extent(values);
        }

        function yDomain() {
            var values = [];
            for (var s = 0; s < series.length; s++) {
                if (hidden[s]) continue;
                for (var i = 0; i < series[s].y.length; i++) {
                    var value = Number(series[s].y[i]);
                    if (!yLog || value > 0) values.push(value);
                }
            }
            var refs = (view.y && view.y.ref) || [];
            for (var r = 0; r < refs.length; r++) {
                var ref = Number(refs[r].y);
                if (!yLog || ref > 0) values.push(ref);
            }
            if (yLog) {
                var dom = logDomain(extent(values)[0], extent(values)[1]);
                if (view.y && typeof view.y.min === "number") dom[0] = view.y.min;
                if (view.y && typeof view.y.max === "number") dom[1] = view.y.max;
                if (dom[0] === dom[1]) { dom[0] = Math.max(1e-12, dom[0] / 10); dom[1] = dom[0] * 10; }
                return dom;
            }
            var raw = rawExtent(values);
            return niceLinearDomain(raw[0], raw[1], {
                min: (view.y && typeof view.y.min === "number") ? view.y.min : null,
                max: (view.y && typeof view.y.max === "number") ? view.y.max : null
            });
        }

        function draw() {
            var pal = palette(fig);
            var width = 720, height = 360;
            var narrowTick = tickFontSize() > 12;
            var xTickDy = narrowTick ? 28 : 18;
            var marginTop = 36, marginBottom = narrowTick ? 64 : 50;
            var plotH = height - marginTop - marginBottom;
            var xRaw = xDomain();
            var xd = xLog ? logDomain(xRaw[0], xRaw[1]) : xRaw;
            var yd = yDomain();
            var yticks = yLog ? logTicks(yd[0], yd[1], 5) : linearTicks(yd[0], yd[1], 5);
            var yTickLabels = yticks.map(function (v) { return yLog ? fmtLogTick(v, false) : fmt(v); });
            var marginLeft = neededLeftMargin(yTickLabels, 58);
            var sy = scaleFn(yd[0], yd[1], marginTop + plotH, marginTop, yLog);

            var endCandidates = [];
            for (var es = 0; es < series.length; es++) {
                if (hidden[es]) continue;
                var hasPts = false;
                for (var ei = 0; ei < series[es].x.length; ei++) {
                    var exv = Number(series[es].x[ei]);
                    var eyv = Number(series[es].y[ei]);
                    if ((xLog && exv <= 0) || (yLog && eyv <= 0)) continue;
                    hasPts = true;
                    break;
                }
                if (!hasPts) continue;
                var lastX = Number(series[es].x[series[es].x.length - 1]);
                var lastY = Number(series[es].y[series[es].y.length - 1]);
                if (!xLog || lastX > 0) {
                    endCandidates.push({
                        lastX: lastX,
                        y: sy((yLog && lastY <= 0) ? yd[0] : lastY),
                        text: series[es].name,
                        cls: colorClass(styles[es].colorIndex)
                    });
                }
            }
            /* 末端系列名规则：绘图区渲染宽度 < 480 px 或相邻系列名垂直间距小于一行字高时，
             * 不画末端系列名，只保留图例，同时回收右侧留白给绘图区。 */
            var stageW = stage.clientWidth || fig.clientWidth || window.innerWidth || width;
            var renderedPlotW = stageW * ((width - marginLeft - 112) / width);
            var endLineHeight = 14;
            var showEndLabels = renderedPlotW >= 480 && endCandidates.length > 0;
            if (showEndLabels && endCandidates.length > 1) {
                var sortedEnds = endCandidates.slice().sort(function (a, b) { return a.y - b.y; });
                for (var li = 1; li < sortedEnds.length; li++) {
                    if (sortedEnds[li].y - sortedEnds[li - 1].y < endLineHeight) {
                        showEndLabels = false;
                        break;
                    }
                }
            }
            var xticks = xLog ?
                chooseLogXTicks(series, xd, marginLeft, showEndLabels ? 112 : 22, width, showEndLabels) :
                linearTicks(xd[0], xd[1], 6);
            var xTickLabels = xticks.map(function (v) { return xLog ? fmtLogTick(v, false) : fmt(v); });
            var marginRight = showEndLabels ? 112 :
                neededRightMargin(xTickLabels[xTickLabels.length - 1], 22);
            var margin = { left: marginLeft, right: marginRight, top: marginTop, bottom: marginBottom };
            var plotW = width - margin.left - margin.right;
            var sx = scaleFn(xd[0], xd[1], margin.left, margin.left + plotW, xLog);
            var root = svgEl("svg", {
                viewBox: "0 0 " + width + " " + height,
                "class": "viz-svg", role: "img", "aria-label": view.title || "曲线图"
            });
            var plot = svgEl("g");
            root.appendChild(plot);
            addSVGRect(plot, margin.left, margin.top, plotW, plotH, "viz-plot-bg");

            root.setAttribute("data-x-log", xLog ? "1" : "0");
            root.setAttribute("data-y-log", yLog ? "1" : "0");
            root.setAttribute("data-x-domain", String(xd[0]) + "," + String(xd[1]));
            root.setAttribute("data-y-domain", String(yd[0]) + "," + String(yd[1]));
            root.setAttribute("data-x-ticks", xticks.map(String).join(","));
            root.setAttribute("data-y-ticks", yticks.map(String).join(","));
            for (var xt = 0; xt < xticks.length; xt++) {
                var xpx = sx(xticks[xt]);
                if (xpx < margin.left - 0.5 || xpx > margin.left + plotW + 0.5) continue;
                addSVGLine(plot, xpx, margin.top, xpx, margin.top + plotH, "viz-grid-line");
                addSVGText(plot, xpx, margin.top + plotH + xTickDy, xTickLabels[xt],
                    "viz-tick", "middle", { "font-size": 10 });
            }
            for (var yt = 0; yt < yticks.length; yt++) {
                var ypx = sy(yticks[yt]);
                if (ypx < margin.top - 0.5 || ypx > margin.top + plotH + 0.5) continue;
                addSVGLine(plot, margin.left, ypx, margin.left + plotW, ypx, "viz-grid-line");
                addSVGText(plot, margin.left - 7, ypx + 3.5, yTickLabels[yt],
                    "viz-tick", "end", { "font-size": 10 });
            }
            addSVGLine(plot, margin.left, margin.top + plotH, margin.left + plotW,
                margin.top + plotH, "viz-axis");
            addSVGLine(plot, margin.left, margin.top, margin.left, margin.top + plotH, "viz-axis");
            if (view.x && view.x.label) {
                addSVGText(plot, margin.left + plotW / 2, height - 8, view.x.label,
                    "viz-axis-title", "middle", { "font-size": 11 });
            }
            if (view.y && view.y.label) {
                addSVGText(plot, margin.left, margin.top - 9, axisLabel(view.y, "值"),
                    "viz-axis-title", "start", { "font-size": 11 });
            }

            var refs = (view.y && view.y.ref) || [];
            for (var refIndex = 0; refIndex < refs.length; refIndex++) {
                var refY = sy(Number(refs[refIndex].y));
                if (refY < margin.top || refY > margin.top + plotH) continue;
                addSVGLine(plot, margin.left, refY, margin.left + plotW, refY,
                    "viz-ref-line");
                addSVGText(plot, margin.left + plotW - 3, refY - 5, refs[refIndex].label,
                    "viz-mark-label", "end", { "font-size": 10 });
            }

            var marks = view.marks || [];
            for (var mi = 0; mi < marks.length; mi++) {
                var mx = sx(Number(marks[mi].x));
                if (mx < margin.left || mx > margin.left + plotW) continue;
                addSVGLine(plot, mx, margin.top, mx, margin.top + plotH, "viz-mark-line");
                addSVGText(plot, mx + 3, margin.top + 12, marks[mi].label,
                    "viz-mark-label", "start", { "font-size": 10 });
            }

            for (var s = 0; s < series.length; s++) {
                if (hidden[s]) continue;
                var path = [];
                for (var i = 0; i < series[s].x.length; i++) {
                    var xv = Number(series[s].x[i]);
                    var yv = Number(series[s].y[i]);
                    if (xLog && xv <= 0) continue;
                    if (yLog && yv <= 0) continue;
                    path.push((path.length ? "L" : "M") + r2(sx(xv)) + " " + r2(sy(yv)));
                }
                if (!path.length) continue;
                var st = styles[s];
                var p = svgEl("path", {
                    d: path.join(" "),
                    "class": "viz-line " + colorClass(st.colorIndex) +
                        (st.dash ? " viz-line-dash" : ""),
                    "data-series": s,
                    "data-dash": st.dash ? "1" : "0"
                });
                plot.appendChild(p);
            }
            if (showEndLabels) {
                for (var lj = 0; lj < endCandidates.length; lj++) {
                    var endX = sx(endCandidates[lj].lastX);
                    var labelX = endX + 6;
                    var anchor = "start";
                    if (labelX + textWidth(endCandidates[lj].text, 10) > width - 3) {
                        labelX = endX - 6;
                        anchor = "end";
                    }
                    addSVGText(plot, labelX, endCandidates[lj].y + 3.5, endCandidates[lj].text,
                        "viz-end-label " + endCandidates[lj].cls, anchor, { "font-size": 10 });
                }
            }

            /* 悬停层：一个透明矩形，鼠标移动时找最近的 x。 */
            var hover = svgEl("g", { "class": "viz-hover-layer" });
            var guide = addSVGLine(hover, 0, margin.top, 0, margin.top + plotH,
                "viz-guide");
            guide.style.display = "none";
            var hit = addSVGRect(hover, margin.left, margin.top, plotW, plotH, "viz-hit");
            hit.setAttribute("data-plot", "1");
            root.appendChild(hover);
            hoverLayer = { node: guide, hit: hit };
            stage.innerHTML = "";
            stage.appendChild(root);
            bindCurveHover(margin, xd, yd);
        }

        function nearest(seriesData, target, log) {
            var best = 0;
            var bestDist = Infinity;
            for (var i = 0; i < seriesData.x.length; i++) {
                var value = Number(seriesData.x[i]);
                if (log && value <= 0) continue;
                var dist = Math.abs((log ? Math.log(value) : value) - target);
                if (dist < bestDist) { bestDist = dist; best = i; }
            }
            return best;
        }

        function bindCurveHover(margin, xd, yd) {
            if (!hoverLayer) return;
            var root = stage.querySelector("svg");
            if (!root) return;
            var width = 720, height = 360;
            var plotW = width - margin.left - margin.right;
            var plotH = height - margin.top - margin.bottom;
            var sx = scaleFn(xd[0], xd[1], margin.left, margin.left + plotW, xLog);
            var sy = scaleFn(yd[0], yd[1], margin.top + plotH, margin.top, yLog);
            var hit = hoverLayer.hit;
            var guide = hoverLayer.node;

            function showAt(clientX, clientY) {
                var rect = root.getBoundingClientRect();
                var px = (clientX - rect.left) / rect.width * width;
                var py = (clientY - rect.top) / rect.height * height;
                if (px < margin.left || px > margin.left + plotW) { tip.hide(); guide.style.display = "none"; return; }
                var frac = (px - margin.left) / plotW;
                var target = xLog ?
                    Math.exp(Math.log(Math.max(xd[0], 1e-12)) +
                        (Math.log(Math.max(xd[1], 1e-12)) - Math.log(Math.max(xd[0], 1e-12))) * frac) :
                    xd[0] + (xd[1] - xd[0]) * frac;
                var lines = [];
                var primaryX = null;
                for (var s = 0; s < series.length; s++) {
                    if (hidden[s]) continue;
                    var index = nearest(series[s], xLog ? Math.log(Math.max(target, 1e-12)) : target, xLog);
                    var xv = Number(series[s].x[index]);
                    var yv = Number(series[s].y[index]);
                    if (primaryX === null) primaryX = xv;
                    var st = styles[s];
                    var dashCls = st.dash ? " viz-line-dash" : "";
                    lines.push({
                        html: '<svg class="viz-tooltip-line-swatch" viewBox="0 0 16 8" width="16" height="8" aria-hidden="true">' +
                            '<line x1="0" y1="4" x2="16" y2="4" class="viz-line ' +
                            colorClass(st.colorIndex) + dashCls + '"></line></svg>' +
                            escapeHTML(series[s].name) + " = " + escapeHTML(fmt(yv))
                    });
                }
                if (primaryX === null) primaryX = target;
                var gx = sx(xLog ? Math.max(primaryX, 1e-12) : primaryX);
                guide.setAttribute("x1", r2(gx));
                guide.setAttribute("x2", r2(gx));
                guide.style.display = "";
                var label = (view.x && view.x.label ? view.x.label + " " : "") + fmt(primaryX);
                lines.unshift(label);
                var hitRect = clientRect(hit);
                var guideClientX = rect.left + gx / width * rect.width;
                var xLo = Math.min(clientX, guideClientX) - 2;
                var xHi = Math.max(clientX, guideClientX) + 2;
                var vwNow = window.innerWidth || document.documentElement.clientWidth;
                var hitCx = hitRect.left + hitRect.width / 2;
                var hitCy = hitRect.top + hitRect.height / 2;
                var anchorRect = vwNow <= 520 ?
                    { left: xLo, right: xHi, top: hitRect.top, bottom: hitRect.bottom } :
                    { left: xLo, right: xHi, top: clientY - 2, bottom: clientY + 2 };
                showTooltip(tip, lines, anchorRect, [
                    { left: hitCx - 2, right: hitCx + 2, top: hitCy - 2, bottom: hitCy + 2 }
                ]);
            }
            hit.addEventListener("mousemove", function (event) { showAt(event.clientX, event.clientY); });
            hit.addEventListener("mouseleave", function () { tip.hide(); guide.style.display = "none"; });
            hit.addEventListener("click", function (event) {
                event.stopPropagation();
                showAt(event.clientX, event.clientY);
            });
        }

        draw();
        return {
            state: {},
            key: function () {},
            setStep: function () {},
            pause: function () {},
            redraw: draw
        };
    }

    function escapeHTML(text) {
        return String(text).replace(/[&<>"']/g, function (ch) {
            return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch];
        });
    }

    /* 类别标签：放得下就横排；否则按宽度折成最多两行（优先在空格处断行）；
     * 两行还放不下才旋转。任何情况下都不截断文字。 */
    function wrapCategoryLabel(text, maxWidth, fontSize, maxLines) {
        var s = String(text);
        if (textWidth(s, fontSize) <= maxWidth) {
            return { mode: "horizontal", lines: [s] };
        }
        if (maxLines >= 2 && s.indexOf(" ") >= 0) {
            var bestSplit = null;
            var bestDiff = Infinity;
            for (var sp = 0; sp < s.length; sp++) {
                if (s[sp] !== " ") continue;
                var a = s.slice(0, sp).trim();
                var b = s.slice(sp + 1).trim();
                if (!a || !b) continue;
                var wa = textWidth(a, fontSize);
                var wb = textWidth(b, fontSize);
                if (wa <= maxWidth && wb <= maxWidth) {
                    var diff = Math.abs(wa - wb);
                    if (diff < bestDiff) {
                        bestDiff = diff;
                        bestSplit = [a, b];
                    }
                }
            }
            if (bestSplit) {
                return { mode: "wrap", lines: bestSplit };
            }
        }
        var chars = Array.from(s);
        var lines = [];
        var current = "";
        for (var i = 0; i < chars.length; i++) {
            var next = current + chars[i];
            if (current && textWidth(next, fontSize) > maxWidth) {
                lines.push(current);
                current = chars[i];
            } else {
                current = next;
            }
        }
        if (current || !lines.length) lines.push(current);
        if (lines.length <= maxLines) {
            return { mode: lines.length > 1 ? "wrap" : "horizontal", lines: lines };
        }
        return { mode: "rotate", lines: [s] };
    }

    /* ------------------------------------------------------------------ *
     * bar
     * ------------------------------------------------------------------ */

    function initBar(fig, stage, view) {
        var tip = makeTooltip(fig);
        var series = view.series || [];
        var categories = view.categories || [];
        var yLog = !!(view.y && view.y.log);
        var yPercent = !!(view.y && view.y.percent);
        var hidden = [];
        for (var i = 0; i < series.length; i++) hidden.push(false);
        var legend = el("div", "viz-legend");
        fig.insertBefore(legend, stage);
        buildLegend();

        function buildLegend() {
            legend.innerHTML = "";
            for (var j = 0; j < series.length; j++) {
                (function (index) {
                    var node = el("button", "viz-legend-item");
                    node.type = "button";
                    node.setAttribute("aria-pressed", hidden[index] ? "false" : "true");
                    node.appendChild(el("span", "viz-swatch " + colorClass(index)));
                    node.appendChild(el("span", "viz-legend-text", series[index].name));
                    if (hidden[index]) node.classList.add("viz-off");
                    node.addEventListener("click", function () {
                        hidden[index] = !hidden[index];
                        buildLegend();
                        draw();
                    });
                    legend.appendChild(node);
                })(j);
            }
        }

        function valuesRange() {
            var values = [];
            for (var s = 0; s < series.length; s++) {
                if (hidden[s]) continue;
                for (var i = 0; i < series[s].values.length; i++) {
                    var v = Number(series[s].values[i]);
                    if (!yLog || v > 0) values.push(v);
                }
            }
            var raw = rawExtent(values);
            if (yLog) {
                var dom = logDomain(raw[0], raw[1]);
                if (view.y && typeof view.y.min === "number" && view.y.min > 0) dom[0] = view.y.min;
                else if (raw[0] > 0 && log10(raw[0]) - log10(dom[0]) < 0.08) dom[0] /= 10;
                if (view.y && typeof view.y.max === "number" && view.y.max > 0) dom[1] = view.y.max;
                if (dom[0] >= dom[1]) dom[1] = dom[0] * 10;
                return dom;
            }
            return niceLinearDomain(raw[0], raw[1], {
                min: (view.y && typeof view.y.min === "number") ? view.y.min : null,
                max: (view.y && typeof view.y.max === "number") ? view.y.max : null,
                pinZeroLo: true,
                pinZeroHi: true
            });
        }

        function valueLabel(value) {
            if (yPercent) return pct(value);
            var unit = view.y && view.y.unit ? view.y.unit : "";
            return fmt(value) + unit;
        }

        function tickLabel(value) {
            if (yLog) return fmtLogTick(value, yPercent);
            return yPercent ? pct(value) : fmt(value);
        }

        function draw() {
            var pal = palette(fig);
            var horizontal = !!view.horizontal;
            var visible = [];
            for (var s = 0; s < series.length; s++) if (!hidden[s]) visible.push(s);
            var width = 720;
            var narrowScreen = typeof window !== "undefined" && window.innerWidth <= 520;
            var catFont = tickFontSize();
            var valFont = narrowScreen ? 16 : 10;
            var titleFont = narrowScreen ? 19 : 11;
            var dom = valuesRange();
            var ticks = yLog ? logTicks(dom[0], dom[1], 5) : linearTicks(dom[0], dom[1], 5);
            var tickLabels = ticks.map(tickLabel);

            var longest = 0;
            for (var c = 0; c < categories.length; c++) {
                longest = Math.max(longest, textWidth(categories[c], horizontal ? Math.max(11, catFont) : catFont));
            }
            var marginLeft = horizontal ?
                Math.min(200, Math.max(70, longest + 18)) :
                neededLeftMargin(tickLabels, 58);
            var marginRight = horizontal ?
                neededRightMargin(tickLabels[tickLabels.length - 1], 56) : 22;

            var labelPlans = null;
            var labelBand = 0;
            var verticalBottom = Math.max(54, Math.ceil(catFont * 1.4 + 20));
            var rotateAngle = 28;
            if (!horizontal) {
                labelBand = (width - marginLeft - marginRight) / Math.max(1, categories.length);
                rotateAngle = labelBand < catFont * 2.4 ? 42 : 28;
                labelPlans = [];
                var rotateWidth = 0;
                var hasWrap = false;
                for (var lp = 0; lp < categories.length; lp++) {
                    var plan = wrapCategoryLabel(categories[lp], labelBand - 4, catFont, 2);
                    labelPlans.push(plan);
                    if (plan.mode === "wrap") hasWrap = true;
                    if (plan.mode === "rotate") {
                        rotateWidth = Math.max(rotateWidth, textWidth(categories[lp], catFont));
                    }
                }
                if (hasWrap) {
                    verticalBottom = Math.max(verticalBottom,
                        Math.ceil(catFont * 1.15 + 4 + catFont * 1.25 + 16));
                }
                if (rotateWidth) {
                    verticalBottom = Math.max(verticalBottom,
                        Math.ceil(catFont * 1.15 + rotateWidth * Math.sin(rotateAngle * Math.PI / 180) + catFont + 16));
                }
            }
            /* 纵轴标题与绘图区顶部之间留出至少一行数值标签的高度，
             * 避免最高的柱子顶部数值和纵轴标题重叠。 */
            var titleY = titleFont + 6;
            var marginTop = horizontal ? 18 : Math.max(46, titleY + valFont + 18);
            var margin = horizontal ?
                { left: marginLeft, right: marginRight, top: marginTop, bottom: narrowScreen ? 56 : 46 } :
                { left: marginLeft, right: marginRight, top: marginTop, bottom: verticalBottom };
            var height = horizontal ?
                Math.max(260, categories.length * 34 + 90) :
                Math.max(380, margin.top + 280 + margin.bottom);
            var plotW = width - margin.left - margin.right;
            var plotH = height - margin.top - margin.bottom;
            var root = svgEl("svg", {
                viewBox: "0 0 " + width + " " + height,
                "class": "viz-svg", role: "img", "aria-label": view.title || "柱状图"
            });
            root.setAttribute("data-horizontal", horizontal ? "1" : "0");
            root.setAttribute("data-y-log", yLog ? "1" : "0");
            root.setAttribute("data-y-domain", String(dom[0]) + "," + String(dom[1]));
            root.setAttribute("data-y-ticks", ticks.map(String).join(","));
            var plot = svgEl("g");
            root.appendChild(plot);
            addSVGRect(plot, margin.left, margin.top, plotW, plotH, "viz-plot-bg");

            var stageW = stage.clientWidth || fig.clientWidth || window.innerWidth || width;
            /* 数值不为 0 的柱子至少画 2 px 高（窄屏缩放后也保持 ≥ 2 px 可见）。 */
            var minBarPx = Math.max(2, 2 * width / Math.max(200, stageW));
            var showValues = visible.length > 0 && visible.length * categories.length <= 16;
            var valueLabelNodes = [];

            if (horizontal) {
                var sx = scaleFn(dom[0], dom[1], margin.left, margin.left + plotW, yLog);
                var zero = yLog ? margin.left : sx(0);
                for (var t = 0; t < ticks.length; t++) {
                    var tx = sx(ticks[t]);
                    if (tx < margin.left - 0.5 || tx > margin.left + plotW + 0.5) continue;
                    addSVGLine(plot, tx, margin.top, tx, margin.top + plotH, "viz-grid-line");
                    addSVGText(plot, tx, margin.top + plotH + (narrowScreen ? 22 : 17), tickLabels[t],
                        "viz-tick", "middle", { "font-size": 10 });
                }
                if (zero >= margin.left && zero <= margin.left + plotW) {
                    addSVGLine(plot, zero, margin.top, zero, margin.top + plotH, "viz-axis");
                }
                var band = plotH / categories.length;
                var barH = Math.min(28, band * 0.72 / Math.max(1, visible.length));
                var actualBarH = Math.max(2, barH - 3);
                for (var ci = 0; ci < categories.length; ci++) {
                    addSVGText(plot, margin.left - 8, margin.top + ci * band + band / 2 + 4,
                        truncate(categories[ci], margin.left - 12, 11),
                        "viz-cat-label", "end", { "font-size": 11 });
                    for (var vi = 0; vi < visible.length; vi++) {
                        var si = visible[vi];
                        var value = Number(series[si].values[ci]);
                        var barX, barW_px;
                        if (yLog) {
                            barX = margin.left;
                            barW_px = value > 0 ? Math.max(minBarPx, sx(value) - margin.left) : 0;
                        } else {
                            var x0 = sx(Math.min(0, value));
                            var x1 = sx(Math.max(0, value));
                            barW_px = value === 0 ? 0 : Math.max(minBarPx, x1 - x0);
                            barX = value >= 0 ? x0 : x1 - barW_px;
                        }
                        var y0 = margin.top + ci * band + (band - barH * visible.length) / 2 + vi * barH;
                        var bar = addSVGRect(plot, barX, y0, barW_px, actualBarH,
                            "viz-bar " + colorClass(si), {
                                "data-series": si, "data-category": ci, "data-value": fmt(value)
                            });
                        bar.style.fill = cssColor(si);
                        if (showValues) {
                            valueLabelNodes.push(addSVGText(plot,
                                (yLog || value >= 0) ? barX + barW_px + 4 : barX - 4,
                                y0 + actualBarH / 2 + 3.5,
                                valueLabel(value), "viz-value-label",
                                (yLog || value >= 0) ? "start" : "end", { "font-size": 10 }));
                        }
                    }
                }
                addSVGText(plot, margin.left + plotW / 2, height - 8,
                    (view.y && view.y.label) || "值", "viz-axis-title", "middle", { "font-size": 11 });
            } else {
                var sy = scaleFn(dom[0], dom[1], margin.top + plotH, margin.top, yLog);
                var yzero = yLog ? (margin.top + plotH) : sy(0);
                for (var yt = 0; yt < ticks.length; yt++) {
                    var yy = sy(ticks[yt]);
                    if (yy < margin.top - 0.5 || yy > margin.top + plotH + 0.5) continue;
                    addSVGLine(plot, margin.left, yy, margin.left + plotW, yy, "viz-grid-line");
                    addSVGText(plot, margin.left - 7, yy + 3.5, tickLabels[yt],
                        "viz-tick", "end", { "font-size": 10 });
                }
                addSVGLine(plot, margin.left, yzero, margin.left + plotW, yzero, "viz-axis");
                addSVGLine(plot, margin.left, margin.top, margin.left, margin.top + plotH, "viz-axis");
                var bandW = plotW / categories.length;
                var barW = Math.min(46, bandW * 0.78 / Math.max(1, visible.length));
                var actualBarW = Math.max(2, barW - 3);
                var labelY = margin.top + plotH;
                var labelBaseOffset = Math.round(catFont * 1.15) + 4;
                var lineDy = Math.round(catFont * 1.25);
                for (var cj = 0; cj < categories.length; cj++) {
                    var cx = margin.left + cj * bandW + bandW / 2;
                    var plan = labelPlans[cj];
                    var labelNode;
                    if (plan.mode === "rotate") {
                        var rotY = labelY + labelBaseOffset;
                        labelNode = addSVGText(plot, cx, rotY, categories[cj],
                            "viz-cat-label", "end", {
                                "font-size": 10,
                                "data-label-mode": "rotate",
                                "data-band": r2(bandW),
                                "data-text-width": r2(textWidth(categories[cj], catFont))
                            });
                        labelNode.setAttribute("transform",
                            "rotate(-" + rotateAngle + " " + r2(cx) + " " + r2(rotY) + ")");
                    } else {
                        labelNode = addSVGText(plot, cx, labelY + labelBaseOffset, "", "viz-cat-label",
                            "middle", {
                                "font-size": 10,
                                "data-label-mode": plan.mode,
                                "data-band": r2(bandW),
                                "data-text-width": r2(textWidth(categories[cj], catFont))
                            });
                        for (var ln = 0; ln < plan.lines.length; ln++) {
                            var line = svgEl("tspan", {
                                x: r2(cx), dy: ln === 0 ? 0 : lineDy
                            });
                            line.textContent = plan.lines[ln];
                            labelNode.appendChild(line);
                        }
                    }
                    for (var vk = 0; vk < visible.length; vk++) {
                        var sk = visible[vk];
                        var val = Number(series[sk].values[cj]);
                        var barH_px, barY;
                        if (yLog) {
                            var logTop = sy(val);
                            var logBottom = margin.top + plotH;
                            barH_px = val > 0 ? Math.max(minBarPx, logBottom - logTop) : 0;
                            barY = logBottom - barH_px;
                        } else {
                            var yTop = sy(Math.max(0, val));
                            var yBottom = sy(Math.min(0, val));
                            barH_px = val === 0 ? 0 : Math.max(minBarPx, yBottom - yTop);
                            barY = val >= 0 ? yBottom - barH_px : yTop;
                        }
                        var bx = cx - (barW * visible.length) / 2 + vk * barW;
                        var barNode = addSVGRect(plot, bx, barY, actualBarW,
                            barH_px, "viz-bar " + colorClass(sk), {
                                "data-series": sk, "data-category": cj, "data-value": fmt(val)
                            });
                        barNode.style.fill = cssColor(sk);
                        if (showValues) {
                            valueLabelNodes.push(addSVGText(plot, bx + actualBarW / 2,
                                (yLog || val >= 0) ? barY - 4 : barY + barH_px + valFont + 3,
                                valueLabel(val), "viz-value-label", "middle", { "font-size": 10 }));
                        }
                    }
                }
                addSVGText(plot, margin.left, titleY, axisLabel(view.y, "值"),
                    "viz-axis-title", "start", { "font-size": 11 });
            }
            stage.innerHTML = "";
            stage.appendChild(root);
            /* 柱顶数值标签按实际外框去重，避免多系列或窄屏时互相压字。 */
            if (valueLabelNodes.length > 1) {
                var keptBoxes = [];
                for (var vl = 0; vl < valueLabelNodes.length; vl++) {
                    var vnode = valueLabelNodes[vl];
                    var vbb;
                    try { vbb = vnode.getBBox(); } catch (err) { continue; }
                    var vbox = {
                        left: vbb.x - 2, right: vbb.x + vbb.width + 2,
                        top: vbb.y - 2, bottom: vbb.y + vbb.height + 2
                    };
                    var collides = false;
                    for (var kb = 0; kb < keptBoxes.length; kb++) {
                        if (overlapArea(vbox, keptBoxes[kb]) > 0) { collides = true; break; }
                    }
                    if (collides) {
                        vnode.remove();
                    } else {
                        keptBoxes.push(vbox);
                    }
                }
            }
            bindBarHover();
        }

        function bindBarHover() {
            var root = stage.querySelector("svg");
            if (!root) return;
            function show(bar) {
                var si = Number(bar.getAttribute("data-series"));
                var ci = Number(bar.getAttribute("data-category"));
                var value = Number(bar.getAttribute("data-value"));
                showTooltip(tip, [categories[ci], series[si].name + " = " + valueLabel(value)],
                    clientRect(bar));
            }
            root.addEventListener("mouseover", function (event) {
                var bar = event.target.closest ? event.target.closest(".viz-bar") : null;
                if (bar) show(bar);
            });
            root.addEventListener("mouseleave", function () { tip.hide(); });
            root.addEventListener("click", function (event) {
                var bar = event.target.closest ? event.target.closest(".viz-bar") : null;
                if (!bar) return;
                event.stopPropagation();
                show(bar);
            });
        }

        draw();
        return { state: {}, key: function () {}, setStep: function () {}, pause: function () {}, redraw: draw };
    }

    /* ------------------------------------------------------------------ *
     * hist
     * ------------------------------------------------------------------ */

    function initHist(fig, stage, view) {
        var tip = makeTooltip(fig);
        var edges = view.edges || [];
        var series = view.series || [];
        var logY = !!(view.y && view.y.log);
        var legend = el("div", "viz-legend viz-legend-static");
        fig.insertBefore(legend, stage);
        for (var li = 0; li < series.length; li++) {
            var item = el("span", "viz-legend-item");
            item.appendChild(el("span", "viz-swatch " + colorClass(li)));
            item.appendChild(el("span", "viz-legend-text", series[li].name));
            legend.appendChild(item);
        }

        function draw() {
            var pal = palette(fig);
            var width = 720, height = 360;
            var xd = [Number(edges[0]), Number(edges[edges.length - 1])];
            var maxCount = 1;
            for (var s = 0; s < series.length; s++) {
                for (var i = 0; i < series[s].counts.length; i++) {
                    maxCount = Math.max(maxCount, Number(series[s].counts[i]));
                }
            }
            var yd = logY ? logDomain(1, Math.max(1, maxCount)) :
                niceLinearDomain(0, maxCount, {
                    min: (view.y && typeof view.y.min === "number") ? view.y.min : null,
                    max: (view.y && typeof view.y.max === "number") ? view.y.max : null,
                    pinZeroLo: true
                });
            var xticks = linearTicks(xd[0], xd[1], 6);
            var yticks = logY ? logTicks(yd[0], yd[1], 4) : linearTicks(yd[0], yd[1], 5);
            var xTickLabels = xticks.map(fmt);
            var yTickLabels = yticks.map(function (v) { return logY ? fmtLogTick(v, false) : fmt(v); });
            var narrowTick = tickFontSize() > 12;
            var xTickDy = narrowTick ? 28 : 18;
            var margin = {
                left: neededLeftMargin(yTickLabels, 58),
                right: neededRightMargin(xTickLabels[xTickLabels.length - 1], 22),
                top: 38,
                bottom: narrowTick ? 64 : 50
            };
            var plotW = width - margin.left - margin.right;
            var plotH = height - margin.top - margin.bottom;
            var sx = scaleFn(xd[0], xd[1], margin.left, margin.left + plotW, false);
            var sy = scaleFn(yd[0], yd[1], margin.top + plotH, margin.top, logY);
            var root = svgEl("svg", {
                viewBox: "0 0 " + width + " " + height,
                "class": "viz-svg", role: "img", "aria-label": view.title || "直方图"
            });
            root.setAttribute("data-y-log", logY ? "1" : "0");
            root.setAttribute("data-y-domain", String(yd[0]) + "," + String(yd[1]));
            var plot = svgEl("g");
            root.appendChild(plot);
            addSVGRect(plot, margin.left, margin.top, plotW, plotH, "viz-plot-bg");
            for (var xt = 0; xt < xticks.length; xt++) {
                var xpx = sx(xticks[xt]);
                addSVGLine(plot, xpx, margin.top, xpx, margin.top + plotH, "viz-grid-line");
                addSVGText(plot, xpx, margin.top + plotH + xTickDy, xTickLabels[xt],
                    "viz-tick", "middle", { "font-size": 10 });
            }
            root.setAttribute("data-y-ticks", yticks.map(String).join(","));
            for (var yt = 0; yt < yticks.length; yt++) {
                var ypx = sy(yticks[yt]);
                if (ypx < margin.top - 0.5 || ypx > margin.top + plotH + 0.5) continue;
                addSVGLine(plot, margin.left, ypx, margin.left + plotW, ypx, "viz-grid-line");
                addSVGText(plot, margin.left - 7, ypx + 3.5, yTickLabels[yt],
                    "viz-tick", "end", { "font-size": 10 });
            }
            addSVGLine(plot, margin.left, margin.top + plotH, margin.left + plotW,
                margin.top + plotH, "viz-axis");
            addSVGLine(plot, margin.left, margin.top, margin.left, margin.top + plotH, "viz-axis");
            if (view.x && view.x.label) {
                addSVGText(plot, margin.left + plotW / 2, height - 8, view.x.label,
                    "viz-axis-title", "middle", { "font-size": 11 });
            }
            if (view.y && view.y.label) {
                addSVGText(plot, margin.left, margin.top - 9, axisLabel(view.y, "值"),
                    "viz-axis-title", "start", { "font-size": 11 });
            }
            for (var mi = 0; mi < (view.marks || []).length; mi++) {
                var mx = sx(Number(view.marks[mi].x));
                if (mx < margin.left || mx > margin.left + plotW) continue;
                addSVGLine(plot, mx, margin.top, mx, margin.top + plotH, "viz-mark-line");
                addSVGText(plot, mx + 3, margin.top + 12, view.marks[mi].label,
                    "viz-mark-label", "start", { "font-size": 10 });
            }
            for (var si = 0; si < series.length; si++) {
                var counts = series[si].counts;
                var base = margin.top + plotH;
                var d = "M " + r2(sx(edges[0])) + " " + r2(base);
                for (var bi = 0; bi < counts.length; bi++) {
                    var count = Number(counts[bi]);
                    var y = (logY && count <= 0) ? base : sy(Math.max(logY ? 1 : 0, count));
                    var x0 = sx(edges[bi]);
                    var x1 = sx(edges[bi + 1]);
                    d += " L " + r2(x0) + " " + r2(y) + " L " + r2(x1) + " " + r2(y);
                }
                d += " L " + r2(sx(edges[edges.length - 1])) + " " + r2(base) + " Z";
                var path = svgEl("path", { d: d, "class": "viz-hist-path " + colorClass(si) });
                path.style.fill = cssColor(si);
                path.style.stroke = cssColor(si);
                plot.appendChild(path);
            }
            for (var hi = 0; hi < edges.length - 1; hi++) {
                var hit = addSVGRect(plot, sx(edges[hi]), margin.top,
                    sx(edges[hi + 1]) - sx(edges[hi]), plotH, "viz-bin-hit", {
                        "data-bin": hi, "data-x0": fmt(edges[hi]), "data-x1": fmt(edges[hi + 1])
                    });
                hit.style.fill = "transparent";
            }
            stage.innerHTML = "";
            stage.appendChild(root);
            bindHistHover();
        }

        function bindHistHover() {
            var root = stage.querySelector("svg");
            if (!root) return;
            function show(hit) {
                var index = Number(hit.getAttribute("data-bin"));
                var lines = [fmt(edges[index]) + " – " + fmt(edges[index + 1])];
                for (var s = 0; s < series.length; s++) {
                    lines.push({
                        html: '<span class="viz-tooltip-swatch ' + colorClass(s) + '"></span>' +
                            escapeHTML(series[s].name) + " = " + escapeHTML(fmt(series[s].counts[index]))
                    });
                }
                showTooltip(tip, lines, clientRect(hit));
            }
            root.addEventListener("mouseover", function (event) {
                var hit = event.target.closest ? event.target.closest(".viz-bin-hit") : null;
                if (hit) show(hit);
            });
            root.addEventListener("mouseleave", function () { tip.hide(); });
            root.addEventListener("click", function (event) {
                var hit = event.target.closest ? event.target.closest(".viz-bin-hit") : null;
                if (!hit) return;
                event.stopPropagation();
                show(hit);
            });
        }

        draw();
        return { state: {}, key: function () {}, setStep: function () {}, pause: function () {}, redraw: draw };
    }

    /* ------------------------------------------------------------------ *
     * scatter
     * ------------------------------------------------------------------ */

    function initScatter(fig, stage, view) {
        var tip = makeTooltip(fig);
        var points = view.points || [];
        var groups = Array.isArray(view.groups) ? view.groups : null;
        var groupAt = {};
        if (groups) {
            for (var gi = 0; gi < groups.length; gi++) groupAt[groups[gi]] = gi;
        }
        var hidden = [];
        if (groups) {
            for (var hi = 0; hi < groups.length; hi++) hidden.push(false);
        }
        var labelMode = view.labels || "auto";
        var legend = null;
        if (groups) {
            legend = el("div", "viz-legend");
            fig.insertBefore(legend, stage);
            buildLegend();
        }

        function groupOf(point) {
            if (!groups) return 0;
            var index = groupAt[point.group];
            return typeof index === "number" ? index : 0;
        }

        function buildLegend() {
            legend.innerHTML = "";
            for (var i = 0; i < groups.length; i++) {
                (function (index) {
                    var node = el("button", "viz-legend-item");
                    node.type = "button";
                    node.setAttribute("aria-pressed", hidden[index] ? "false" : "true");
                    if (hidden[index]) node.classList.add("viz-off");
                    node.appendChild(el("span", "viz-swatch " + colorClass(index)));
                    node.appendChild(el("span", "viz-legend-text", groups[index]));
                    node.addEventListener("click", function () {
                        hidden[index] = !hidden[index];
                        node.classList.toggle("viz-off", hidden[index]);
                        node.setAttribute("aria-pressed", hidden[index] ? "false" : "true");
                        draw();
                    });
                    legend.appendChild(node);
                })(i);
            }
        }

        function axisDomain(key, log) {
            var values = [];
            for (var i = 0; i < points.length; i++) {
                var value = Number(points[i][key]);
                if (!isFinite(value)) continue;
                if (log && value <= 0) continue;
                values.push(value);
            }
            var dom = extent(values);
            if (log) return logDomain(dom[0], dom[1]);
            var pad = (dom[1] - dom[0]) * 0.04;
            return [dom[0] - pad, dom[1] + pad];
        }

        function pointRadius() {
            var count = points.length;
            if (count > 1200) return 2.2;
            if (count > 400) return 2.8;
            if (count > 120) return 3.4;
            return 4;
        }

        function shouldLabel(point) {
            if (labelMode === "none") return false;
            if (labelMode === "all") return true;
            return points.length <= 60 || point.show === true;
        }

        /* 标签不许互相压住：按“右、左、上、下、斜角”的顺序找第一个空位，
         * 找不到就省略。用 30px 的网格记已占的矩形，点很多时也不用两两比较。 */
        function labelLayout() {
            var cell = 30;
            var occupied = Object.create(null);
            function keysFor(rect) {
                var keys = [];
                var x0 = Math.floor(rect.left / cell);
                var x1 = Math.floor(rect.right / cell);
                var y0 = Math.floor(rect.top / cell);
                var y1 = Math.floor(rect.bottom / cell);
                for (var x = x0; x <= x1; x++) {
                    for (var y = y0; y <= y1; y++) keys.push(x + ":" + y);
                }
                return keys;
            }
            function isFree(rect) {
                var keys = keysFor(rect);
                for (var k = 0; k < keys.length; k++) {
                    var bucket = occupied[keys[k]];
                    if (!bucket) continue;
                    for (var b = 0; b < bucket.length; b++) {
                        if (overlapArea(rect, bucket[b]) > 0) return false;
                    }
                }
                return true;
            }
            function reserve(rect) {
                var keys = keysFor(rect);
                for (var k = 0; k < keys.length; k++) {
                    if (!occupied[keys[k]]) occupied[keys[k]] = [];
                    occupied[keys[k]].push(rect);
                }
            }
            return { isFree: isFree, reserve: reserve };
        }

        function labelRect(x, y, anchor, text, fontSize) {
            var width = textWidth(text, fontSize) * 1.15 + 8;
            var left = anchor === "start" ? x - 3 : (anchor === "end" ? x - width + 3 : x - width / 2);
            return {
                left: left,
                right: left + width,
                top: y - fontSize * 1.0 - 4,
                bottom: y + fontSize * 0.35 + 4
            };
        }

        function segmentsIntersect(a1x, a1y, a2x, a2y, b1x, b1y, b2x, b2y) {
            function cross(ox, oy, ax, ay, bx, by) {
                return (ax - ox) * (by - oy) - (ay - oy) * (bx - ox);
            }
            var d1 = cross(a1x, a1y, a2x, a2y, b1x, b1y);
            var d2 = cross(a1x, a1y, a2x, a2y, b2x, b2y);
            var d3 = cross(b1x, b1y, b2x, b2y, a1x, a1y);
            var d4 = cross(b1x, b1y, b2x, b2y, a2x, a2y);
            return ((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) &&
                ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0));
        }

        function draw() {
            tip.hide();
            var width = 720, height = 420;
            var xLog = !!(view.x && view.x.log);
            var yLog = !!(view.y && view.y.log);
            var xd = axisDomain("x", xLog);
            var yd = axisDomain("y", yLog);
            var yticks = yLog ? logTicks(yd[0], yd[1], 5) : linearTicks(yd[0], yd[1], 5);
            var yTickLabels = yticks.map(function (v) { return yLog ? fmtLogTick(v, false) : fmt(v); });
            var marginLeft = neededLeftMargin(yTickLabels, 62);
            var xticks = xLog ?
                chooseLogXTicks([{ x: points.map(function (p) { return p.x; }) }], xd, marginLeft, 28, width, false) :
                linearTicks(xd[0], xd[1], 6);
            var xTickLabels = xticks.map(function (v) { return xLog ? fmtLogTick(v, false) : fmt(v); });
            var narrowTick = tickFontSize() > 12;
            var xTickDy = narrowTick ? 28 : 18;
            var margin = {
                left: marginLeft,
                right: neededRightMargin(xTickLabels[xTickLabels.length - 1], 28),
                top: 36,
                bottom: narrowTick ? 66 : 52
            };
            var plotW = width - margin.left - margin.right;
            var plotH = height - margin.top - margin.bottom;
            var sx = scaleFn(xd[0], xd[1], margin.left, margin.left + plotW, xLog);
            var sy = scaleFn(yd[0], yd[1], margin.top + plotH, margin.top, yLog);
            var root = svgEl("svg", {
                viewBox: "0 0 " + width + " " + height,
                "class": "viz-svg viz-scatter", role: "img", "aria-label": view.title || "散点图"
            });
            root.setAttribute("data-x-log", xLog ? "1" : "0");
            root.setAttribute("data-y-log", yLog ? "1" : "0");
            root.setAttribute("data-x-domain", String(xd[0]) + "," + String(xd[1]));
            root.setAttribute("data-y-domain", String(yd[0]) + "," + String(yd[1]));
            root.setAttribute("data-x-ticks", xticks.map(String).join(","));
            root.setAttribute("data-y-ticks", yticks.map(String).join(","));
            var plot = svgEl("g");
            root.appendChild(plot);
            addSVGRect(plot, margin.left, margin.top, plotW, plotH, "viz-plot-bg");
            for (var xt = 0; xt < xticks.length; xt++) {
                var xpx = sx(xticks[xt]);
                if (xpx < margin.left - 0.5 || xpx > margin.left + plotW + 0.5) continue;
                addSVGLine(plot, xpx, margin.top, xpx, margin.top + plotH, "viz-grid-line");
                addSVGText(plot, xpx, margin.top + plotH + xTickDy, xTickLabels[xt],
                    "viz-tick", "middle", { "font-size": 10 });
            }
            for (var yt = 0; yt < yticks.length; yt++) {
                var ypx = sy(yticks[yt]);
                if (ypx < margin.top - 0.5 || ypx > margin.top + plotH + 0.5) continue;
                addSVGLine(plot, margin.left, ypx, margin.left + plotW, ypx, "viz-grid-line");
                addSVGText(plot, margin.left - 7, ypx + 3.5, yTickLabels[yt],
                    "viz-tick", "end", { "font-size": 10 });
            }
            addSVGLine(plot, margin.left, margin.top + plotH, margin.left + plotW,
                margin.top + plotH, "viz-axis");
            addSVGLine(plot, margin.left, margin.top, margin.left, margin.top + plotH,
                "viz-axis");
            addSVGText(plot, margin.left + plotW / 2, height - 8,
                axisLabel(view.x, "x"), "viz-axis-title", "middle", { "font-size": 11 });
            addSVGText(plot, margin.left, margin.top - 9,
                axisLabel(view.y, "y"), "viz-axis-title", "start", { "font-size": 11 });

            var pointLayer = svgEl("g");
            var leaderLayer = svgEl("g");
            var labelLayer = svgEl("g");
            root.appendChild(pointLayer);
            root.appendChild(leaderLayer);
            root.appendChild(labelLayer);
            var radius = pointRadius();
            var pointNodes = [];
            var visibleCoords = [];
            var labels = labelLayout();
            var labelNodes = [];
            var leaderNodes = [];
            var leaderByIndex = Object.create(null);

            for (var i = 0; i < points.length; i++) {
                var point = points[i];
                var group = groupOf(point);
                if (groups && hidden[group]) continue;
                var xv = Number(point.x), yv = Number(point.y);
                if (xLog && xv <= 0) continue;
                if (yLog && yv <= 0) continue;
                var cx = sx(xv), cy = sy(yv);
                visibleCoords.push({ x: cx, y: cy, index: i });
                var circle = svgEl("circle", {
                    cx: r2(cx), cy: r2(cy), r: radius,
                    "class": "viz-point " + colorClass(group),
                    "data-index": i, "data-group": groups ? point.group : "",
                    "data-x": fmt(xv), "data-y": fmt(yv)
                });
                pointLayer.appendChild(circle);
                pointNodes[i] = circle;

                /* 点和点挤在一起时，透明的命中圈保证悬停仍能选中每个点。 */
                var hit = svgEl("circle", {
                    cx: r2(cx), cy: r2(cy), r: Math.max(radius + 3, 7),
                    "class": "viz-point-hit", "data-index": i
                });
                pointLayer.appendChild(hit);
            }

            var fontSize = (typeof window !== "undefined" && window.innerWidth <= 520) ? 16 : 10;
            var labeledItems = [];
            for (var li = 0; li < points.length; li++) {
                var lp = points[li];
                if (!shouldLabel(lp)) continue;
                var lg = groupOf(lp);
                if (groups && hidden[lg]) continue;
                var lx = Number(lp.x), ly = Number(lp.y);
                if (xLog && lx <= 0) continue;
                if (yLog && ly <= 0) continue;
                labeledItems.push({
                    index: li, point: lp, group: lg,
                    px: sx(lx), py: sy(ly), text: String(lp.label)
                });
            }

            var plotBounds = {
                left: margin.left + 2,
                right: margin.left + plotW - 2,
                top: margin.top + 2,
                bottom: margin.top + plotH - 2
            };
            var placedLeaders = [];

            function inPlot(rect) {
                return rect.left >= plotBounds.left && rect.right <= plotBounds.right &&
                    rect.top >= plotBounds.top && rect.bottom <= plotBounds.bottom;
            }

            function hitsOtherLabeledDot(rect, selfIndex) {
                var padR = radius + 2;
                for (var k = 0; k < labeledItems.length; k++) {
                    var other = labeledItems[k];
                    if (other.index === selfIndex) continue;
                    var dot = {
                        left: other.px - padR, right: other.px + padR,
                        top: other.py - padR, bottom: other.py + padR
                    };
                    if (overlapArea(rect, dot) > 0) return true;
                }
                return false;
            }

            function countCoveredPoints(rect, selfIndex) {
                if (visibleCoords.length > 600) return 0;
                var count = 0;
                for (var k = 0; k < visibleCoords.length; k++) {
                    var pt = visibleCoords[k];
                    if (pt.index === selfIndex) continue;
                    if (pt.x + radius >= rect.left && pt.x - radius <= rect.right &&
                        pt.y + radius >= rect.top && pt.y - radius <= rect.bottom) {
                        count++;
                    }
                }
                return count;
            }

            for (var lk = 0; lk < labeledItems.length; lk++) {
                var item = labeledItems[lk];
                var px = item.px, py = item.py, text = item.text;
                var nearCandidates = [
                    { x: px + radius + 4, y: py + fontSize * 0.35, anchor: "start" },
                    { x: px - radius - 4, y: py + fontSize * 0.35, anchor: "end" },
                    { x: px, y: py - radius - 4, anchor: "middle" },
                    { x: px, y: py + radius + fontSize * 0.9 + 2, anchor: "middle" },
                    { x: px + radius + 3, y: py - radius - 2, anchor: "start" },
                    { x: px - radius - 3, y: py - radius - 2, anchor: "end" },
                    { x: px + radius + 3, y: py + radius + fontSize * 0.8 + 1, anchor: "start" },
                    { x: px - radius - 3, y: py + radius + fontSize * 0.8 + 1, anchor: "end" }
                ];
                var chosen = null;
                for (var c = 0; c < nearCandidates.length; c++) {
                    var nrect = labelRect(nearCandidates[c].x, nearCandidates[c].y,
                        nearCandidates[c].anchor, text, fontSize);
                    if (!inPlot(nrect)) continue;
                    if (!labels.isFree(nrect)) continue;
                    if (hitsOtherLabeledDot(nrect, item.index)) continue;
                    chosen = { pos: nearCandidates[c], rect: nrect, leader: null };
                    break;
                }
                if (!chosen) {
                    /* 点挤在一起时向外延展，用短引线把标签引到空位。 */
                    var awayX = 0, awayY = 0;
                    var clusterRadius = fontSize * 3.2;
                    for (var nb = 0; nb < labeledItems.length; nb++) {
                        if (nb === lk) continue;
                        var dx = px - labeledItems[nb].px;
                        var dy = py - labeledItems[nb].py;
                        var dist = Math.sqrt(dx * dx + dy * dy);
                        if (dist > 0.01 && dist < clusterRadius) {
                            var w = 1 / Math.max(4, dist);
                            awayX += (dx / dist) * w;
                            awayY += (dy / dist) * w;
                        }
                    }
                    var baseAngle = (awayX !== 0 || awayY !== 0) ? Math.atan2(awayY, awayX) : -Math.PI / 4;
                    var dists = fontSize > 12 ? [24, 36, 50, 66] : [18, 28, 40, 54];
                    var best = null;
                    for (var di = 0; di < dists.length && !best; di++) {
                        var rad = dists[di];
                        for (var ai = 0; ai < 16; ai++) {
                            var offset = (ai % 2 === 0 ? ai / 2 : -Math.ceil(ai / 2)) * (Math.PI / 8);
                            var theta = baseAngle + offset;
                            var cos = Math.cos(theta), sin = Math.sin(theta);
                            var ex = px + cos * rad;
                            var ey = py + sin * rad;
                            var anchor, tx, ty;
                            if (cos > 0.35) {
                                anchor = "start"; tx = ex + 2; ty = ey + fontSize * 0.35;
                            } else if (cos < -0.35) {
                                anchor = "end"; tx = ex - 2; ty = ey + fontSize * 0.35;
                            } else if (sin < 0) {
                                anchor = "middle"; tx = ex; ty = ey - 3;
                            } else {
                                anchor = "middle"; tx = ex; ty = ey + fontSize * 0.85 + 2;
                            }
                            var lrect = labelRect(tx, ty, anchor, text, fontSize);
                            if (!inPlot(lrect)) continue;
                            if (!labels.isFree(lrect)) continue;
                            if (hitsOtherLabeledDot(lrect, item.index)) continue;
                            var sx1 = px + cos * (radius + 1.5);
                            var sy1 = py + sin * (radius + 1.5);
                            var crossings = 0;
                            for (var pl = 0; pl < placedLeaders.length; pl++) {
                                var seg = placedLeaders[pl];
                                if (segmentsIntersect(sx1, sy1, ex, ey, seg.x1, seg.y1, seg.x2, seg.y2)) {
                                    crossings++;
                                }
                            }
                            var score = crossings * 100 + countCoveredPoints(lrect, item.index) * 3 +
                                Math.abs(offset) * 4;
                            if (!best || score < best.score) {
                                best = {
                                    score: score,
                                    pos: { x: tx, y: ty, anchor: anchor },
                                    rect: lrect,
                                    leader: { x1: sx1, y1: sy1, x2: ex, y2: ey }
                                };
                            }
                        }
                    }
                    if (best) chosen = best;
                }
                if (!chosen) continue;
                labels.reserve(chosen.rect);
                if (chosen.leader) {
                    placedLeaders.push(chosen.leader);
                    var leaderNode = addSVGLine(leaderLayer,
                        chosen.leader.x1, chosen.leader.y1, chosen.leader.x2, chosen.leader.y2,
                        "viz-point-leader " + colorClass(item.group),
                        { "data-index": item.index, "data-group": item.point.group || "" });
                    leaderNodes.push(leaderNode);
                    leaderByIndex[item.index] = leaderNode;
                }
                var labelNode = addSVGText(labelLayer, chosen.pos.x, chosen.pos.y, text,
                    "viz-point-label " + colorClass(item.group), chosen.pos.anchor, {
                        "font-size": 10, "data-index": item.index, "data-group": item.point.group || ""
                    });
                labelNodes.push(labelNode);
            }

            stage.innerHTML = "";
            stage.appendChild(root);

            /* 上面是估算的矩形；真正排完字后再按实际外框删掉重叠的标签，
             * 保证任何两个标签都不相交（宁可少写，也不叠字）。 */
            if (labelNodes.length) {
                var cell = 32;
                var occupied = Object.create(null);
                function keys(rect) {
                    var out = [];
                    for (var gx = Math.floor(rect.left / cell); gx <= Math.floor(rect.right / cell); gx++) {
                        for (var gy = Math.floor(rect.top / cell); gy <= Math.floor(rect.bottom / cell); gy++) {
                            out.push(gx + ":" + gy);
                        }
                    }
                    return out;
                }
                for (var ln = 0; ln < labelNodes.length; ln++) {
                    var node = labelNodes[ln];
                    var bb;
                    try { bb = node.getBBox(); } catch (err) { continue; }
                    /* 外框多留 3px：文字描边和浏览器取整都不算在 getBBox 里。 */
                    var box = {
                        left: bb.x - 3, right: bb.x + bb.width + 3,
                        top: bb.y - 3, bottom: bb.y + bb.height + 3
                    };
                    var free = true;
                    var cellKeys = keys(box);
                    for (var ck = 0; ck < cellKeys.length && free; ck++) {
                        var bucket = occupied[cellKeys[ck]];
                        if (!bucket) continue;
                        for (var bi = 0; bi < bucket.length; bi++) {
                            if (overlapArea(box, bucket[bi]) > 0) { free = false; break; }
                        }
                    }
                    if (!free) {
                        var removedIdx = node.getAttribute("data-index");
                        if (removedIdx !== null && leaderByIndex[removedIdx]) {
                            leaderByIndex[removedIdx].remove();
                        }
                        node.remove();
                        continue;
                    }
                    for (var rk = 0; rk < cellKeys.length; rk++) {
                        if (!occupied[cellKeys[rk]]) occupied[cellKeys[rk]] = [];
                        occupied[cellKeys[rk]].push(box);
                    }
                }
            }

            function clearFocus() {
                root.classList.remove("viz-has-focus");
                for (var k = 0; k < pointNodes.length; k++) {
                    if (pointNodes[k]) pointNodes[k].classList.remove("viz-on");
                }
                for (var l = 0; l < labelNodes.length; l++) {
                    labelNodes[l].classList.remove("viz-on");
                }
                for (var ld = 0; ld < leaderNodes.length; ld++) {
                    leaderNodes[ld].classList.remove("viz-on");
                }
            }

            function focusGroup(index) {
                var target = groupOf(points[index]);
                root.classList.add("viz-has-focus");
                for (var k = 0; k < pointNodes.length; k++) {
                    if (!pointNodes[k]) continue;
                    pointNodes[k].classList.toggle("viz-on", groupOf(points[k]) === target);
                }
                for (var l = 0; l < labelNodes.length; l++) {
                    var liIndex = Number(labelNodes[l].getAttribute("data-index"));
                    labelNodes[l].classList.toggle("viz-on",
                        isFinite(liIndex) && groupOf(points[liIndex]) === target);
                }
                for (var ld = 0; ld < leaderNodes.length; ld++) {
                    var ldIndex = Number(leaderNodes[ld].getAttribute("data-index"));
                    leaderNodes[ld].classList.toggle("viz-on",
                        isFinite(ldIndex) && groupOf(points[ldIndex]) === target);
                }
            }

            function showPoint(hit) {
                var index = Number(hit.getAttribute("data-index"));
                var point = points[index];
                if (!point) return;
                var group = groups ? point.group : "";
                var line = point.label + (group ? " · " + group : "") +
                    "：(" + fmt(point.x) + ", " + fmt(point.y) + ")";
                focusGroup(index);
                showTooltip(tip, [line], clientRect(hit));
                tip.onHide = clearFocus;
            }

            root.addEventListener("mouseover", function (event) {
                var hit = event.target && event.target.closest ?
                    event.target.closest(".viz-point-hit") : null;
                if (hit) showPoint(hit);
            });
            root.addEventListener("mouseout", function (event) {
                var hit = event.target && event.target.closest ?
                    event.target.closest(".viz-point-hit") : null;
                if (!hit) return;
                var to = event.relatedTarget;
                if (to && hit.contains(to)) return;
                tip.hide();
                clearFocus();
            });
            root.addEventListener("mouseleave", function () {
                tip.hide();
                clearFocus();
            });
            root.addEventListener("click", function (event) {
                var hit = event.target && event.target.closest ?
                    event.target.closest(".viz-point-hit") : null;
                if (!hit) return;
                event.stopPropagation();
                showPoint(hit);
            });
        }

        draw();
        return {
            state: {}, key: function () {}, setStep: function () {}, pause: function () {},
            redraw: draw
        };
    }

    /* ------------------------------------------------------------------ *
     * gen
     * ------------------------------------------------------------------ */

    function softmaxWithRest(logits, temperature, rest) {
        var t = Math.max(0.01, Number(temperature) || 1);
        var hasRest = typeof rest === "number" && isFinite(rest) && rest >= 0 && rest < 1;
        if (!logits.length) return { probs: [], restProb: hasRest ? rest : 0, hasRest: hasRest };
        var maxLogit = -Infinity;
        var minLogit = Infinity;
        for (var i = 0; i < logits.length; i++) {
            if (logits[i][1] > maxLogit) maxLogit = logits[i][1];
            if (logits[i][1] < minLogit) minLogit = logits[i][1];
        }
        var useRest = hasRest && rest > 0;
        var logRestT = -Infinity;
        if (useRest) {
            var sum1 = 0;
            for (var s = 0; s < logits.length; s++) {
                sum1 += Math.exp(logits[s][1] - maxLogit);
            }
            var logRest1 = Math.log(sum1 || 1) + Math.log(rest / (1 - rest));
            /* 其余候选的 logit 均不高于边界 minLogit，按边界 logit 随温度近似缩放尾部质量，
             * T=1 时精确还原 (1 - rest) * softmax(logits) 与 rest。 */
            logRestT = logRest1 + (minLogit - maxLogit) * (1 / t - 1);
        }
        var shift = useRest ? Math.max(0, logRestT) : 0;
        var probs = [];
        var sum = 0;
        for (var j = 0; j < logits.length; j++) {
            var w = Math.exp((logits[j][1] - maxLogit) / t - shift);
            probs.push(w);
            sum += w;
        }
        var restWeight = useRest ? Math.exp(logRestT - shift) : 0;
        var total = (sum + restWeight) || 1;
        for (var k = 0; k < probs.length; k++) probs[k] /= total;
        return { probs: probs, restProb: restWeight / total, hasRest: hasRest };
    }

    function samplingView(step, temperature, topP) {
        var logits = (step.logits || []).map(function (pair) {
            return [String(pair[0]), Number(pair[1])];
        });
        var rest = (typeof step.rest === "number" && isFinite(step.rest) &&
            step.rest >= 0 && step.rest < 1) ? step.rest : null;
        var res = softmaxWithRest(logits, temperature, rest);
        var items = [];
        for (var i = 0; i < res.probs.length; i++) {
            items.push({ token: logits[i][0], prob: res.probs[i], isRest: false });
        }
        items.sort(function (a, b) { return b.prob - a.prob; });
        var cumulative = 0;
        var keptSum = 0;
        var keep = [];
        var p = clamp(Number(topP), 0.05, 1);
        for (var j = 0; j < items.length; j++) {
            var isKept = cumulative < p - 1e-12;
            keep.push(isKept);
            if (isKept) keptSum += items[j].prob;
            cumulative += items[j].prob;
        }
        var restItem = null;
        if (res.hasRest && rest > 0) {
            var restKeep = cumulative < p - 1e-12 && res.restProb > 0;
            var restKept = restKeep ? Math.min(res.restProb, Math.max(0, p - cumulative)) : 0;
            if (restKeep) keptSum += restKept;
            restItem = {
                token: "其余",
                prob: res.restProb,
                raw: res.restProb,
                keep: restKeep,
                keptMass: restKept,
                isRest: true
            };
        }
        for (var k = 0; k < items.length; k++) {
            items[k].keep = keep[k];
            items[k].shown = keep[k] ? items[k].prob / (keptSum || 1) : 0;
            items[k].raw = items[k].prob;
        }
        if (restItem) {
            restItem.shown = restItem.keep ? restItem.keptMass / (keptSum || 1) : 0;
            items.push(restItem);
        }
        return {
            items: items,
            hasRest: res.hasRest,
            restBase: rest,
            restItem: restItem,
            count: logits.length
        };
    }

    function initGen(fig, stage, view) {
        var tip = makeTooltip(fig);
        var steps = view.steps || [];
        var sampling = !!view.sampling;
        var state = {
            step: 0, playing: false, autoplay: !REDUCED, timer: null, observer: null,
            temperature: 1, topP: 0.9
        };
        var controls = null;
        var shell = el("div", "viz-gen");
        var textEl = el("div", "viz-gen-text");
        var srcEl = el("div", "viz-gen-src");
        var scaleEl = el("div", "viz-cand-scale");
        var candsEl = el("div", "viz-gen-cands");
        var infoEl = el("div", "viz-gen-info");
        var samplingEl = el("div", "viz-gen-sampling");
        shell.appendChild(textEl);
        if (view.src) shell.appendChild(srcEl);
        shell.appendChild(scaleEl);
        shell.appendChild(candsEl);
        shell.appendChild(infoEl);
        if (sampling) shell.appendChild(samplingEl);
        stage.appendChild(shell);

        if (sampling) {
            samplingEl.appendChild(makeSlider("温度", "temperature", 0.1, 2, 0.05,
                state.temperature, function (value) {
                    state.temperature = value;
                    state.autoplay = false;
                    renderCandidates();
                }));
            samplingEl.appendChild(makeSlider("top-p", "topP", 0.05, 1, 0.01,
                state.topP, function (value) {
                    state.topP = value;
                    state.autoplay = false;
                    renderCandidates();
                }));
        }

        function makeSlider(label, role, min, max, step, value, onInput) {
            var wrap = el("label", "viz-slider");
            wrap.appendChild(el("span", "viz-slider-label", label));
            var input = el("input");
            input.type = "range";
            input.min = String(min);
            input.max = String(max);
            input.step = String(step);
            input.value = String(value);
            input.setAttribute("data-role", role);
            input.setAttribute("aria-label", label);
            var out = el("span", "viz-slider-value", fmt(value));
            wrap.appendChild(input);
            wrap.appendChild(out);
            input.addEventListener("input", function () {
                out.textContent = fmt(Number(input.value));
                onInput(Number(input.value));
            });
            return wrap;
        }

        function stopPlaying() {
            state.playing = false;
            if (state.timer) clearTimeout(state.timer);
            state.timer = null;
            setPlayButton(controls ? controls.buttons : {}, false);
            if (controls) controls.buttons.play.classList.remove("viz-on");
        }

        function schedule() {
            if (state.timer) clearTimeout(state.timer);
            state.timer = null;
            if (!state.playing) return;
            state.timer = setTimeout(function () {
                if (!state.playing) return;
                if (state.step < steps.length - 1) {
                    state.step += 1;
                    draw();
                    schedule();
                } else {
                    stopPlaying();
                }
            }, 1200);
        }

        function setStep(value) {
            state.step = clamp(Math.trunc(value), 0, steps.length - 1);
            draw();
        }

        function draw() {
            commonData(fig, state);
            renderText();
            renderSrc();
            renderCandidates();
            renderInfo();
            if (controls) {
                controls.counter.textContent = (state.step + 1) + " / " + steps.length;
                if (controls.range) controls.range.value = String(state.step);
            }
        }

        function renderText() {
            textEl.innerHTML = "";
            var prompt = view.prompt || [];
            for (var i = 0; i < prompt.length; i++) {
                textEl.appendChild(el("span", "viz-gen-prompt", prompt[i]));
            }
            for (var j = 0; j < steps.length; j++) {
                var token = el("span", "viz-gen-char", steps[j].chosen);
                token.setAttribute("data-step", String(j));
                token.setAttribute("role", "button");
                token.tabIndex = 0;
                if (j === state.step) token.classList.add("viz-current");
                else if (j > state.step) token.classList.add("viz-future");
                if (j === state.step) token.setAttribute("aria-current", "step");
                (function (index) {
                    token.addEventListener("click", function (event) {
                        event.stopPropagation();
                        state.autoplay = false;
                        stopPlaying();
                        tip.hide();
                        setStep(index);
                    });
                })(j);
                textEl.appendChild(token);
            }
        }

        function renderSrc() {
            if (!view.src) return;
            srcEl.innerHTML = "";
            var attn = steps[state.step].attn || [];
            var max = 0;
            for (var i = 0; i < attn.length; i++) max = Math.max(max, Number(attn[i]));
            if (max <= 0) max = 1;
            var pal = palette(fig);
            srcEl.appendChild(el("span", "viz-gen-src-label", view.srcLabel || "原文"));
            for (var j = 0; j < view.src.length; j++) {
                var token = el("span", "viz-gen-src-token", view.src[j]);
                var value = Number(attn[j]);
                var t = clamp(value / max, 0, 1);
                var bg = mix(pal.box, pal.colors[0], 0.12 + 0.88 * t);
                token.style.background = rgb(bg);
                token.style.color = readableOn(bg);
                token.setAttribute("data-attn", fmt(value));
                token.setAttribute("data-index", String(j));
                srcEl.appendChild(token);
            }
        }

        function renderCandidates() {
            var step = steps[state.step];
            var items;
            var sampled = null;
            if (sampling) {
                sampled = samplingView(step, state.temperature, state.topP);
                items = sampled.items;
            } else {
                items = (step.cands || []).map(function (pair) {
                    return { token: String(pair[0]), prob: Number(pair[1]), shown: Number(pair[1]),
                        keep: true, raw: Number(pair[1]), isRest: false };
                });
            }
            /* 非采样回放按整张图所有步骤里的最大候选概率定满格；采样回放
             * 的概率已经重新归一化，满格固定 100%。 */
            var scale = 1;
            if (!sampling) {
                var allMax = 0;
                for (var s = 0; s < steps.length; s++) {
                    var cands = steps[s].cands || [];
                    for (var c = 0; c < cands.length; c++) {
                        allMax = Math.max(allMax, Number(cands[c][1]));
                    }
                }
                var scaleOptions = [0.1, 0.25, 0.5, 1];
                scale = scaleOptions[scaleOptions.length - 1];
                for (var o = 0; o < scaleOptions.length; o++) {
                    if (allMax <= scaleOptions[o] + 1e-12) { scale = scaleOptions[o]; break; }
                }
            }
            var scalePrefix = "";
            if (sampling && sampled) {
                if (sampled.hasRest) {
                    if (sampled.restItem) {
                        var rShown = sampled.restItem.keep ? sampled.restItem.shown : sampled.restItem.raw;
                        scalePrefix = "含其余候选（" + genPct(rShown) +
                            (sampled.restItem.keep ? "" : "，已截掉") + "）· ";
                    } else {
                        scalePrefix = "含其余候选（0%）· ";
                    }
                    scaleEl.setAttribute("data-rest", "1");
                } else {
                    scalePrefix = "只按前 " + sampled.count + " 个候选重新归一化 · ";
                    scaleEl.removeAttribute("data-rest");
                }
                scaleEl.setAttribute("data-sampling", "1");
            } else {
                scaleEl.removeAttribute("data-sampling");
                scaleEl.removeAttribute("data-rest");
            }
            scaleEl.textContent = scalePrefix + "满格 = " + pct(scale);
            scaleEl.setAttribute("data-scale", String(scale));
            candsEl.innerHTML = "";
            for (var i = 0; i < items.length; i++) {
                var item = items[i];
                var rowCls = "viz-cand" +
                    (!item.isRest && item.token === step.chosen ? " viz-selected" : "") +
                    (item.isRest ? " viz-cand-rest" : "") +
                    (item.keep ? "" : " viz-cut");
                var row = el("div", rowCls);
                row.setAttribute("data-token", item.token);
                row.setAttribute("data-prob", String(item.shown));
                if (item.isRest) row.setAttribute("data-rest", "1");
                if (!item.keep) row.setAttribute("data-cut", "1");
                var token = el("span", "viz-cand-token", item.token);
                var track = el("span", "viz-cand-track");
                var fill = el("span", "viz-cand-fill");
                var shown = item.keep ? item.shown : (sampling ? item.raw : item.shown);
                fill.style.width = Math.round(clamp(shown / scale, 0, 1) * 100) + "%";
                track.appendChild(fill);
                var value = el("span", "viz-cand-pct", item.keep ? genPct(item.shown) : genPct(item.raw));
                row.appendChild(token);
                row.appendChild(track);
                row.appendChild(value);
                if (!item.keep) row.appendChild(el("span", "viz-cand-cut", "截掉"));
                candsEl.appendChild(row);
            }
        }

        function renderInfo() {
            var step = steps[state.step];
            infoEl.textContent = step.info || "";
            infoEl.style.display = step.info ? "" : "none";
        }

        if (steps.length > 1) {
            controls = makeControls(stage, { label: "生成回放控制" });
            controls.range = el("input", "viz-step-range");
            controls.range.type = "range";
            controls.range.min = "0";
            controls.range.max = String(steps.length - 1);
            controls.range.step = "1";
            controls.range.value = "0";
            controls.range.setAttribute("aria-label", "步数");
            controls.controls.appendChild(controls.range);
            controls.range.addEventListener("input", function () {
                state.autoplay = false;
                stopPlaying();
                setStep(Number(controls.range.value));
            });
            controls.controls.addEventListener("click", function (event) {
                var button = event.target.closest("button[data-act]");
                if (!button) return;
                var act = button.getAttribute("data-act");
                state.autoplay = false;
                if (act === "replay") {
                    stopPlaying();
                    state.step = 0;
                    draw();
                    state.playing = true;
                    setPlayButton(controls.buttons, true);
                    schedule();
                } else if (act === "prev") {
                    stopPlaying();
                    setStep(state.step - 1);
                } else if (act === "next") {
                    stopPlaying();
                    setStep(state.step + 1);
                } else if (act === "play") {
                    state.playing = !state.playing;
                    setPlayButton(controls.buttons, state.playing);
                    if (state.playing) schedule(); else stopPlaying();
                }
            });
        }

        stage.addEventListener("mouseover", function (event) {
            var row = event.target.closest ? event.target.closest(".viz-cand") : null;
            if (!row) return;
            var isRest = row.getAttribute("data-rest") === "1";
            var token = row.querySelector(".viz-cand-token");
            var pctText = row.querySelector(".viz-cand-pct");
            var cut = row.classList.contains("viz-cut");
            var name = isRest ? "其余未录候选" : (token ? token.textContent : "");
            showTooltip(tip, [
                name + " · " + (pctText ? pctText.textContent : "") + (cut ? "（截掉）" : "")
            ], clientRect(row));
        });
        stage.addEventListener("mouseover", function (event) {
            var token = event.target.closest ? event.target.closest(".viz-gen-src-token") : null;
            if (!token) return;
            showTooltip(tip, [
                token.textContent + " · 注意力 " + token.getAttribute("data-attn")
            ], clientRect(token));
        });
        stage.addEventListener("mouseover", function (event) {
            var char = event.target.closest ? event.target.closest(".viz-gen-char") : null;
            if (!char) return;
            var index = Number(char.getAttribute("data-step"));
            showTooltip(tip, ["第 " + (index + 1) + " 步：" + char.textContent],
                clientRect(char));
        });
        stage.addEventListener("mouseleave", function () { tip.hide(); });
        stage.addEventListener("click", function (event) {
            var row = event.target.closest ? event.target.closest(".viz-cand") : null;
            if (row) {
                event.stopPropagation();
                var isRest = row.getAttribute("data-rest") === "1";
                var token = row.querySelector(".viz-cand-token");
                var pctText = row.querySelector(".viz-cand-pct");
                var cut = row.classList.contains("viz-cut");
                var name = isRest ? "其余未录候选" : (token ? token.textContent : "");
                showTooltip(tip, [
                    name + " · " + (pctText ? pctText.textContent : "") + (cut ? "（截掉）" : "")
                ], clientRect(row));
                return;
            }
            var source = event.target.closest ? event.target.closest(".viz-gen-src-token") : null;
            if (!source) return;
            event.stopPropagation();
            showTooltip(tip, [
                source.textContent + " · 注意力 " + source.getAttribute("data-attn")
            ], clientRect(source));
        });

        function key(key) {
            if (steps.length <= 1) return;
            if (key === "ArrowLeft") { state.autoplay = false; stopPlaying(); setStep(state.step - 1); }
            else if (key === "ArrowRight") { state.autoplay = false; stopPlaying(); setStep(state.step + 1); }
            else if (key === "Home") { state.autoplay = false; stopPlaying(); setStep(0); }
            else if (key === " " || key === "Spacebar") {
                state.autoplay = false;
                state.playing = !state.playing;
                setPlayButton(controls.buttons, state.playing);
                if (state.playing) schedule(); else stopPlaying();
            }
        }

        draw();
        if (steps.length > 1) {
            state.observer = watchVisibility(fig, function (visible) {
                if (!visible) {
                    if (state.autoplay) stopPlaying();
                    return;
                }
                if (!state.autoplay || state.playing) return;
                if (state.step === steps.length - 1) state.step = 0;
                draw();
                state.playing = true;
                setPlayButton(controls.buttons, true);
                schedule();
            });
        }

        return {
            state: state,
            key: key,
            setStep: setStep,
            pause: function () { state.autoplay = false; stopPlaying(); },
            redraw: draw
        };
    }

    /* ------------------------------------------------------------------ *
     * strip
     * ------------------------------------------------------------------ */

    function initStrip(fig, stage, view) {
        var tip = makeTooltip(fig);
        var tokens = view.tokens || [];
        var tracks = view.tracks || [];
        var state = { track: 0 };
        var trackBar = el("div", "viz-buttons viz-tracks");
        var legend = el("div", "viz-legend viz-legend-static");
        fig.insertBefore(trackBar, stage);
        fig.insertBefore(legend, stage);
        var strip = el("div", "viz-strip");
        stage.appendChild(strip);
        var spans = [];

        for (var i = 0; i < tokens.length; i++) {
            var token = tokens[i];
            if (token === "\n") {
                strip.appendChild(el("br"));
                spans.push(null);
                continue;
            }
            var span = el("span", "viz-token", token);
            span.setAttribute("data-index", String(i));
            span.style.whiteSpace = "pre";
            strip.appendChild(span);
            spans.push(span);
        }

        function buildTrackBar() {
            trackBar.innerHTML = "";
            for (var t = 0; t < tracks.length; t++) {
                (function (index) {
                    var button = el("button", "viz-chip", tracks[index].name);
                    button.type = "button";
                    button.setAttribute("data-index", String(index));
                    button.setAttribute("aria-pressed", index === state.track ? "true" : "false");
                    button.addEventListener("click", function () {
                        state.track = index;
                        buildTrackBar();
                        apply();
                    });
                    trackBar.appendChild(button);
                })(t);
            }
        }

        function trackColor(track, value, pal) {
            if (track.catNames) {
                return categoryColor(pal, Number(value));
            }
            var range = track.range || extent(track.values);
            var lo = Number(range[0]), hi = Number(range[1]);
            if (track.diverging) {
                var bound = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
                if (value < 0) return mix(pal.box, pal.colors[0], Math.min(1, -value / bound));
                return mix(pal.box, pal.colors[1], Math.min(1, value / bound));
            }
            var span = hi - lo || 1;
            var t = clamp((value - lo) / span, 0, 1);
            return mix(pal.box, pal.colors[0], 0.12 + t * 0.88);
        }

        function apply() {
            var track = tracks[state.track];
            var pal = palette(fig);
            commonData(fig, state);
            fig.setAttribute("data-track", String(state.track));
            for (var i = 0; i < spans.length; i++) {
                var span = spans[i];
                if (!span) continue;
                var raw = track.catNames ? track.cats[i] : Number(track.values[i]);
                var color = trackColor(track, raw, pal);
                span.style.background = rgb(color);
                span.style.color = readableOn(color);
                span.setAttribute("data-value", fmt(raw));
            }
            legend.innerHTML = "";
            if (track.catNames) {
                for (var c = 0; c < track.catNames.length; c++) {
                    var item = el("span", "viz-legend-item");
                    var sw = el("span", "viz-swatch");
                    sw.style.background = rgb(categoryColor(pal, c));
                    item.appendChild(sw);
                    item.appendChild(el("span", "viz-legend-text", track.catNames[c]));
                    legend.appendChild(item);
                }
            } else {
                var lo = track.range ? Number(track.range[0]) : extent(track.values)[0];
                var hi = track.range ? Number(track.range[1]) : extent(track.values)[1];
                legend.appendChild(el("span", "viz-legend-text", fmt(lo)));
                var gradient = el("span", "viz-legend-gradient");
                if (track.diverging) {
                    gradient.style.background = "linear-gradient(90deg," +
                        rgb(pal.colors[0]) + "," + rgb(pal.box) + "," + rgb(pal.colors[1]) + ")";
                } else {
                    gradient.style.background = "linear-gradient(90deg," +
                        rgb(mix(pal.box, pal.colors[0], 0.12)) + "," + rgb(pal.colors[0]) + ")";
                }
                legend.appendChild(gradient);
                legend.appendChild(el("span", "viz-legend-text", fmt(hi)));
            }
        }

        function showToken(span) {
            var track = tracks[state.track];
            var index = Number(span.getAttribute("data-index"));
            var value = track.catNames ? track.catNames[track.cats[index]] : fmt(Number(track.values[index]));
            var char = tokens[index] === "\n" ? "换行" : tokens[index];
            showTooltip(tip, [char + " · " + track.name + "：" + value], clientRect(span));
        }

        stage.addEventListener("mouseover", function (event) {
            var span = event.target.closest ? event.target.closest(".viz-token") : null;
            if (span) showToken(span);
        });
        stage.addEventListener("mouseleave", function () { tip.hide(); });
        stage.addEventListener("click", function (event) {
            var span = event.target.closest ? event.target.closest(".viz-token") : null;
            if (!span) return;
            event.stopPropagation();
            showToken(span);
        });

        buildTrackBar();
        apply();
        return {
            state: state,
            key: function () {},
            setStep: function () {},
            pause: function () {},
            redraw: apply
        };
    }

    /* ------------------------------------------------------------------ *
     * tokens
     * ------------------------------------------------------------------ */

    function initTokens(fig, stage, view) {
        var tip = makeTooltip(fig);
        var samples = view.samples || [];
        var state = { sample: 0 };
        var bar = el("div", "viz-toolbar");
        var buttons = el("div", "viz-buttons viz-token-samples");
        var count = el("span", "viz-count");
        bar.appendChild(buttons);
        bar.appendChild(count);
        fig.insertBefore(bar, stage);
        var pieces = el("div", "viz-pieces");
        stage.appendChild(pieces);

        function buildButtons() {
            buttons.innerHTML = "";
            for (var i = 0; i < samples.length; i++) {
                (function (index) {
                    var button = el("button", "viz-chip", samples[index].name);
                    button.type = "button";
                    button.setAttribute("data-index", String(index));
                    button.setAttribute("aria-pressed", index === state.sample ? "true" : "false");
                    button.addEventListener("click", function () {
                        state.sample = index;
                        buildButtons();
                        draw();
                    });
                    buttons.appendChild(button);
                })(i);
            }
        }

        function draw() {
            var sample = samples[state.sample];
            commonData(fig, state);
            pieces.innerHTML = "";
            for (var i = 0; i < sample.pieces.length; i++) {
                var piece = sample.pieces[i];
                var text = piece.bytes !== undefined && piece.bytes !== null ?
                    "‹" + piece.bytes + "›" : piece.text;
                var span = el("span", "viz-piece" + (i % 2 ? " viz-piece-alt" : "") +
                    (piece.bytes !== undefined && piece.bytes !== null ? " viz-piece-bytes" : ""), text);
                span.setAttribute("data-index", String(i));
                span.setAttribute("data-id", fmt(piece.id));
                span.setAttribute("data-text", piece.text);
                if (piece.bytes !== undefined && piece.bytes !== null) {
                    span.setAttribute("data-bytes", piece.bytes);
                }
                if (piece.text === "") span.setAttribute("data-empty", "1");
                pieces.appendChild(span);
            }
            count.textContent = "共 " + sample.pieces.length + " 个 token";
        }

        function showPiece(span) {
            var index = Number(span.getAttribute("data-index"));
            var piece = samples[state.sample].pieces[index];
            var lines = [
                (piece.text || "（空）") + " · id " + fmt(piece.id)
            ];
            if (piece.bytes !== undefined && piece.bytes !== null) {
                lines.push("字节 " + piece.bytes + "（半个字）");
            }
            showTooltip(tip, lines, clientRect(span));
        }

        stage.addEventListener("mouseover", function (event) {
            var span = event.target.closest ? event.target.closest(".viz-piece") : null;
            if (span) showPiece(span);
        });
        stage.addEventListener("mouseleave", function () { tip.hide(); });
        stage.addEventListener("click", function (event) {
            var span = event.target.closest ? event.target.closest(".viz-piece") : null;
            if (!span) return;
            event.stopPropagation();
            showPiece(span);
        });

        buildButtons();
        draw();
        return {
            state: state,
            key: function () {},
            setStep: function () {},
            pause: function () {},
            redraw: draw
        };
    }

    /* ------------------------------------------------------------------ *
     * table：预处理器已经画好，这里只补一个悬停提示
     * ------------------------------------------------------------------ */

    function initTable(fig, stage, view) {
        var tip = makeTooltip(fig);
        var table = stage.querySelector("table");
        if (!table) return { state: {}, key: function () {}, setStep: function () {}, pause: function () {}, redraw: function () {} };
        var columns = [];
        var head = table.querySelectorAll("thead th");
        for (var i = 0; i < head.length; i++) columns.push(head[i].textContent);
        stage.addEventListener("mouseover", function (event) {
            var cell = event.target.closest ? event.target.closest("td") : null;
            if (!cell) return;
            var row = cell.parentNode;
            var index = Array.prototype.indexOf.call(row.children, cell);
            var first = row.children[0] ? row.children[0].textContent : "";
            showTooltip(tip, [
                (columns[index] || "值") + "：" + cell.textContent,
                first ? "行：" + first : ""
            ].filter(function (line) { return line !== ""; }), clientRect(cell));
        });
        stage.addEventListener("mouseleave", function () { tip.hide(); });
        stage.addEventListener("click", function (event) {
            var cell = event.target.closest ? event.target.closest("td") : null;
            if (!cell) return;
            event.stopPropagation();
            var row = cell.parentNode;
            var index = Array.prototype.indexOf.call(row.children, cell);
            showTooltip(tip, [(columns[index] || "值") + "：" + cell.textContent],
                clientRect(cell));
        });
        return {
            state: {}, key: function () {}, setStep: function () {}, pause: function () {},
            redraw: function () {}
        };
    }

    /* ------------------------------------------------------------------ *
     * 初始化
     * ------------------------------------------------------------------ */

    function initFigure(fig) {
        var stage = fig.querySelector(".viz-stage");
        var script = fig.querySelector(".viz-spec");
        if (!stage || !script) return null;
        var view;
        try {
            view = JSON.parse(script.textContent);
        } catch (err) {
            stage.textContent = "图的数据读不出来：" + err.message;
            return null;
        }
        var instance;
        try {
            if (view.kind === "heat") instance = initHeat(fig, stage, view);
            else if (view.kind === "curve") instance = initCurve(fig, stage, view);
            else if (view.kind === "bar") instance = initBar(fig, stage, view);
            else if (view.kind === "gen") instance = initGen(fig, stage, view);
            else if (view.kind === "strip") instance = initStrip(fig, stage, view);
            else if (view.kind === "tokens") instance = initTokens(fig, stage, view);
            else if (view.kind === "hist") instance = initHist(fig, stage, view);
            else if (view.kind === "scatter") instance = initScatter(fig, stage, view);
            else if (view.kind === "table") instance = initTable(fig, stage, view);
            else return null;
        } catch (err) {
            stage.textContent = "图绘制失败：" + err.message;
            return null;
        }
        fig._viz = {
            kind: view.kind,
            state: instance.state,
            setStep: instance.setStep,
            pause: instance.pause,
            redraw: instance.redraw
        };
        installKeyboard(fig, instance);
        instances.push({ fig: fig, instance: instance });
        return instance;
    }

    function init() {
        var figures = document.querySelectorAll("figure.viz");
        for (var i = 0; i < figures.length; i++) initFigure(figures[i]);

        document.addEventListener("click", function () {
            /* 数据元素自己的 click 处理会 stopPropagation；能走到这里的点击
             * 都是空白处，关掉提示框（触屏上“点空白处消失”）。 */
            hideAllTooltips();
        });
        var resizeTimer = null;
        var lastWinWidth = window.innerWidth;
        window.addEventListener("resize", function () {
            hideAllTooltips();
            if (window.innerWidth === lastWinWidth) return;
            lastWinWidth = window.innerWidth;
            if (resizeTimer) clearTimeout(resizeTimer);
            resizeTimer = setTimeout(function () {
                resizeTimer = null;
                for (var j = 0; j < instances.length; j++) {
                    var kind = instances[j].fig && instances[j].fig.getAttribute("data-kind");
                    if (kind === "heat" || kind === "curve" || kind === "bar" ||
                        kind === "hist" || kind === "scatter") {
                        try { instances[j].instance.redraw(); } catch (err) { /* 忽略 */ }
                    }
                }
            }, 120);
        });

        /* 主题切换时重新取一次 CSS 变量颜色（热力图、注意力底色需要具体 RGB）。 */
        if (typeof MutationObserver === "function") {
            var pending = false;
            var observer = new MutationObserver(function () {
                if (pending) return;
                pending = true;
                requestAnimationFrame(function () {
                    pending = false;
                    for (var j = 0; j < instances.length; j++) {
                        try { instances[j].instance.redraw(); } catch (err) { /* 忽略 */ }
                    }
                });
            });
            observer.observe(document.documentElement, { attributes: true, attributeFilter: ["class"] });
        }

        var printDetails = [];
        var printSteps = [];
        window.addEventListener("beforeprint", function () {
            printDetails = [];
            printSteps = [];
            var details = document.querySelectorAll("details.viz-text");
            for (var d = 0; d < details.length; d++) {
                printDetails.push(details[d].open);
                details[d].open = true;
            }
            for (var k = 0; k < instances.length; k++) {
                try {
                    if (instances[k].instance.setStep) {
                        var state = instances[k].instance.state;
                        if (state && typeof state.step === "number") {
                            printSteps.push([instances[k].instance, state.step]);
                            instances[k].instance.setStep(1e9);
                        }
                    }
                } catch (err) { /* 忽略 */ }
            }
        });
        window.addEventListener("afterprint", function () {
            var details = document.querySelectorAll("details.viz-text");
            for (var d = 0; d < details.length && d < printDetails.length; d++) {
                details[d].open = printDetails[d];
            }
            for (var s = printSteps.length - 1; s >= 0; s--) {
                try { printSteps[s][0].setStep(printSteps[s][1]); } catch (err) { /* 忽略 */ }
            }
        });
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
