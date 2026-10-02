(() => {
  "use strict";

  if (window.parent === window || window.location.origin === "null") return;

  const origin = window.location.origin;
  const views = new Set([
    "readability", "sparse", "region", "restoration",
    "steering", "early-restoration", "text-reference",
  ]);

  function start() {
    const reportHeading = document.querySelector("main > h1:first-child");
    if (reportHeading?.textContent === "CarDD experiment results") reportHeading.hidden = true;
    if (location.pathname.startsWith("/assets/research/") && !location.pathname.endsWith("/index.html")) {
      const back = document.createElement("a");
      back.href = location.pathname.includes("/images/") ? "../index.html" : "index.html";
      back.textContent = "← Measurement list";
      back.className = "case-back";
      document.body.prepend(back);
    }
    if (document.getElementById("tab-readability")) {
      document.querySelectorAll("body > header, .metrics, .tabs, #global-notice")
        .forEach(element => { element.hidden = true; });
    }
    const heading = document.querySelector(".gradio-container .prose h1");
    if (heading) heading.hidden = true;
    document.querySelectorAll(".table-scroll").forEach(element => {
      if (!element.hasAttribute("tabindex")) element.tabIndex = 0;
    });

    let queued = false;
    let lastHeight = 0;
    function reportHeight() {
      if (queued) return;
      queued = true;
      window.requestAnimationFrame(() => {
        queued = false;
        const assessmentHeading = document.querySelector(".gradio-container h1");
        if (assessmentHeading?.textContent === "CarDD Research Workbench") assessmentHeading.hidden = true;
        const height = Math.min(100000, Math.max(400,
          Math.ceil(document.body.getBoundingClientRect().height)));
        if (height !== lastHeight) {
          lastHeight = height;
          window.parent.postMessage({ type: "demo-height", height }, origin);
        }
      });
    }

    window.addEventListener("message", event => {
      const message = event.data;
      if (event.source !== window.parent || event.origin !== origin
          || !message || message.type !== "demo-view" || !views.has(message.view)) return;
      const tab = document.getElementById("tab-" + message.view);
      if (tab) tab.click();
      else if (typeof window.setRecordedView === "function") window.setRecordedView(message.view);
      reportHeight();
    });
    if (typeof ResizeObserver !== "undefined") {
      new ResizeObserver(reportHeight).observe(document.body);
    }
    document.addEventListener("load", reportHeight, true);
    window.addEventListener("resize", reportHeight);
    window.parent.postMessage({ type: "demo-ready" }, origin);
    reportHeight();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start, { once: true });
  else start();
})();
