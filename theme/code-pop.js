/* “查看完整代码”弹窗。
 *
 * 正文里这样写（不开 JS、打印、阅读器里仍是普通的折叠块）：
 *
 *     <details class="code-pop"><summary>完整代码和输出：2_1_first_call.py</summary>
 *
 *     ```python
 *     {{#include code/ch02/2_1_first_call.py}}
 *     ```
 *
 *     ```text
 *     {{#include code/ch02/2_1_first_call.out}}
 *     ```
 *
 *     </details>
 *
 * 页面加载后换成一个按钮，点了弹出 <dialog>：代码在上，这次运行的输出在下。
 * mdBook 的 book.js 先跑，代码高亮和复制按钮已经加好，这里只是把节点搬进弹窗。
 */
(function () {
    "use strict";

    var ICON = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.7 16.6 4.1 12l4.6-4.6L7.3 6 1.3 12l6 6zm6.6 0 4.6-4.6-4.6-4.6L16.7 6l6 6-6 6z"/></svg>';
    var CLOSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M18.3 5.7 12 12l6.3 6.3-1.4 1.4L10.6 13.4 4.3 19.7 2.9 18.3 9.2 12 2.9 5.7 4.3 4.3l6.3 6.3 6.3-6.3z"/></svg>';

    function el(tag, cls, text) {
        var node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text != null) node.textContent = text;
        return node;
    }

    function build(details) {
        var summary = details.querySelector("summary");
        var title = summary ? summary.textContent.trim() : "完整代码";
        var file = title.indexOf("：") >= 0 ? title.slice(title.indexOf("：") + 1).trim() : "";

        var button = el("button", "code-pop-btn");
        button.type = "button";
        button.innerHTML = ICON;
        button.appendChild(el("span", "code-pop-btn-text", "查看完整代码"));
        if (file) button.appendChild(el("code", "code-pop-btn-file", file));

        var dialog = el("dialog", "code-pop-dialog");
        dialog.setAttribute("aria-label", title);
        var box = el("div", "code-pop-box");
        var head = el("div", "code-pop-head");
        head.appendChild(el("span", "code-pop-title", file || title));
        head.appendChild(el("span", "code-pop-sub", "真实运行过，输出是那一次运行的录制"));
        var close = el("button", "code-pop-close");
        close.type = "button";
        close.setAttribute("aria-label", "关闭");
        close.title = "关闭（Esc）";
        close.innerHTML = CLOSE;
        head.appendChild(close);
        var body = el("div", "code-pop-body");
        body.tabIndex = -1;                 // 打开时焦点落在代码区：方向键直接滚动代码
        body.setAttribute("autofocus", "");
        box.appendChild(head);
        box.appendChild(body);
        dialog.appendChild(box);

        // 把 summary 以外的内容搬进弹窗，给每段代码加一个小标题
        var nodes = Array.prototype.slice.call(details.childNodes);
        nodes.forEach(function (node) {
            if (node === summary) return;
            if (node.nodeType === 1 && node.tagName === "PRE") {
                var code = node.querySelector("code");
                var isOut = code && /language-(text|console)/.test(code.className);
                body.appendChild(el("div", "code-pop-label", isOut ? "这次运行的输出" : "代码"));
            }
            body.appendChild(node);
        });

        var wrap = el("div", "code-pop");
        wrap.appendChild(button);
        wrap.appendChild(dialog);
        details.replaceWith(wrap);

        button.addEventListener("click", function () {
            document.documentElement.classList.add("code-pop-open");
            dialog.showModal();
            body.scrollTop = 0;
        });
        close.addEventListener("click", function () { dialog.close(); });
        dialog.addEventListener("click", function (e) {
            if (e.target === dialog) dialog.close();    // 点到遮罩
        });
        dialog.addEventListener("close", function () {
            document.documentElement.classList.remove("code-pop-open");
            button.focus();
        });
        // mdBook 在 document 上监听方向键翻章、s 键搜索，它的搜索脚本还会对 Esc 调
        // preventDefault（这会让 <dialog> 不再自己关闭）：弹窗里的按键一律不传出去，
        // Esc 自己处理。
        dialog.addEventListener("keydown", function (e) {
            e.stopPropagation();
            if (e.key === "Escape") {
                e.preventDefault();
                dialog.close();
            }
        });
    }

    function init() {
        if (typeof HTMLDialogElement === "undefined") return;   // 太旧的浏览器：保留折叠块
        var all = document.querySelectorAll("details.code-pop");
        for (var i = 0; i < all.length; i++) build(all[i]);
    }

    if (document.readyState === "loading") {
        document.addEventListener("DOMContentLoaded", init);
    } else {
        init();
    }
})();
