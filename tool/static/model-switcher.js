// Shared model-backend switcher. Every tab's nav (and the overview page)
// includes an empty <div id="model-switcher-root"> plus this script -- this
// is the one place the switching logic lives, per the project's convention
// of shared cross-tab infra staying in tool/ rather than copied per tab.
// Switching calls POST /api/backend-info (tool/app.py), which swaps which
// already-loaded ModelBackend every tab's requests use next.
(function () {
  "use strict";

  function renderStatus(status, backendId) {
    status.classList.remove("error");
    status.textContent = backendId === "mock-remote" ? "synthetic demo data" : "real inference";
  }

  function build(root, data) {
    root.innerHTML = "";
    var label = document.createElement("span");
    label.className = "switcher-label";
    label.textContent = "Model backend";
    root.appendChild(label);
    var select = document.createElement("select");
    data.options.forEach(function (opt) {
      var o = document.createElement("option");
      o.value = opt.id;
      o.textContent = opt.label;
      if (opt.id === data.current) {
        o.selected = true;
      }
      select.appendChild(o);
    });
    var status = document.createElement("span");
    status.className = "switcher-status";
    root.appendChild(select);
    root.appendChild(status);
    renderStatus(status, data.current);

    select.addEventListener("change", function () {
      var chosen = select.value;
      var previous = data.current;
      select.disabled = true;
      status.classList.remove("error");
      status.textContent = "switching... (first use of a backend can take up to 20s)";
      fetch("/api/backend-info", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ backend: chosen }),
      })
        .then(function (res) {
          if (!res.ok) {
            throw new Error("switch failed");
          }
          return res.json();
        })
        .then(function (result) {
          data.current = result.current;
          select.disabled = false;
          renderStatus(status, data.current);
        })
        .catch(function () {
          select.value = previous;
          select.disabled = false;
          status.textContent = "switch failed, still on " + previous;
          status.classList.add("error");
        });
    });
  }

  document.addEventListener("DOMContentLoaded", function () {
    var root = document.getElementById("model-switcher-root");
    if (!root) {
      return;
    }
    fetch("/api/backend-info")
      .then(function (res) {
        return res.json();
      })
      .then(function (data) {
        build(root, data);
      })
      .catch(function () {
        root.textContent = "model switcher unavailable";
      });
  });
})();
