/* First Hour Command UI — Safe DOM rendering only (safe DOM APIs only) */
(function () {
  "use strict";

  let appState = null;
  let activeStepIndex = 2;
  let speakEnabled = true;
  let lastFocusedBeforeDialog = null;
  let lastFrameSrc = "";
  let lastScorecardKey = "";
  let stateFetchController = null;

  let map = null;
  let bhuvanLayer = null;
  const layerGroups = {
    sentinel: null,
    population: null,
    roads: null,
    routes: null,
    detections: null,
    recheck: null,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgEl(tag, attrs, text) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {
      Object.keys(attrs).forEach((k) => node.setAttribute(k, String(attrs[k])));
    }
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function makeBadge(label, variant) {
    return el("span", "badge badge-" + variant, label);
  }

  function initMap() {
    if (typeof L === "undefined") {
      const host = document.getElementById("map");
      host.replaceChildren(
        el("p", "status-text", "Map library unavailable offline; vector data panels remain active.")
      );
      return;
    }

    map = L.map("map", {
      center: [13.025, 80.235],
      zoom: 12,
      zoomControl: true,
    });

    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 18,
      attribution: "OpenStreetMap",
    }).addTo(map);

    bhuvanLayer = L.tileLayer.wms("https://bhuvan-vec1.nrsc.gov.in/bhuvan/wms", {
      layers: "india3",
      format: "image/png",
      transparent: true,
      attribution: "ISRO Bhuvan WMS",
    });

    layerGroups.sentinel = L.layerGroup().addTo(map);
    layerGroups.population = L.layerGroup().addTo(map);
    layerGroups.roads = L.layerGroup().addTo(map);
    layerGroups.routes = L.layerGroup().addTo(map);
    layerGroups.detections = L.layerGroup().addTo(map);
    layerGroups.recheck = L.layerGroup().addTo(map);
  }

  function currentSnapshot() {
    if (!appState) return null;
    return appState.snapshots[activeStepIndex] || appState.snapshot;
  }

  function renderHeaderAndNav() {
    const snap = currentSnapshot();
    if (!snap) return;

    document.getElementById("scenario-description").textContent = appState.scenario_description;
    document.getElementById("header-scenario-badge").textContent = appState.scenario_id.toUpperCase();
    document.getElementById("golden-hour-clock").textContent =
      snap.timestep + " / 60m";
    document.getElementById("timeline-label").textContent = snap.timestep;
    const slider = document.getElementById("time-slider");
    slider.value = String(activeStepIndex);
    slider.setAttribute("aria-valuenow", String(activeStepIndex));
    slider.setAttribute(
      "aria-valuetext",
      snap.timestep + " (" + snap.elapsed_minutes + " minutes elapsed)"
    );

    document.querySelectorAll(".btn-scenario").forEach((btn) => {
      const pressed = btn.getAttribute("data-scenario") === appState.scenario_id;
      btn.setAttribute("aria-pressed", pressed ? "true" : "false");
    });

    const uploadBadge = document.getElementById("upload-class-badge");
    if (appState.last_upload_classification) {
      uploadBadge.textContent =
        "UPLOAD: " + appState.last_upload_classification.disaster_type.toUpperCase();
      uploadBadge.className = "badge badge-warning";
    } else {
      uploadBadge.textContent = "SCENARIO: " + snap.timestep;
      uploadBadge.className = "badge badge-info";
    }
  }

  function renderUavPreview() {
    const snap = currentSnapshot();
    if (!snap) return;
    const img = document.getElementById("uav-preview-img");
    if (lastFrameSrc !== snap.annotated_frame_b64) {
      img.src = snap.annotated_frame_b64;
      lastFrameSrc = snap.annotated_frame_b64;
    }
    img.alt = "Annotated UAV frame for " + snap.summary + " with " + snap.detections.length + " tracked detections";
    document.getElementById("uav-caption").textContent =
      snap.summary + " — " + snap.detections.length + " persistent tracks plotted";
  }

  function renderGeorefScorecard() {
    const snap = currentSnapshot();
    if (!snap) return;
    const sc = snap.georef_scorecard;
    const scKey =
      sc.mean_error_m +
      "|" +
      sc.median_error_m +
      "|" +
      sc.p95_error_m +
      "|" +
      sc.max_error_m +
      "|" +
      sc.gcp_count +
      "|" +
      JSON.stringify(sc.distribution_bins);
    if (scKey === lastScorecardKey) return;
    lastScorecardKey = scKey;

    const badge = document.getElementById("georef-pass-badge");
    badge.textContent = sc.passes_target ? "PASS <= 10.0m" : "EXCEEDS 10.0m";
    badge.className = sc.passes_target ? "badge badge-pass" : "badge badge-critical";

    const host = document.getElementById("georef-svg-host");
    const svg = svgEl("svg", {
      viewBox: "0 0 420 205",
      width: "100%",
      height: "205",
      role: "img",
      "aria-label":
        "Georeference Mean Error " + sc.mean_error_m + " meters versus 10 meter target",
    });

    // Background
    svg.appendChild(
      svgEl("rect", { x: 0, y: 0, width: 420, height: 205, rx: 8, fill: "#0b1324" })
    );

    // Mean error vs 10m target horizontal gauge
    svg.appendChild(
      svgEl("text", { x: 14, y: 22, fill: "#cbd5e1", "font-size": 11, "font-weight": 700 },
        "MEAN GEOREF ERROR VS 10.0m TARGET"
      )
    );
    svg.appendChild(
      svgEl("rect", { x: 14, y: 32, width: 392, height: 22, rx: 4, fill: "#1e293b" })
    );
    const maxScale = 12.0;
    const fillW = Math.min(392, Math.max(8, (sc.mean_error_m / maxScale) * 392));
    const targetX = 14 + (10.0 / maxScale) * 392;
    svg.appendChild(
      svgEl("rect", {
        x: 14,
        y: 32,
        width: fillW.toFixed(1),
        height: 22,
        rx: 4,
        fill: sc.passes_target ? "#10b981" : "#ef4444",
      })
    );
    svg.appendChild(
      svgEl("line", {
        x1: targetX.toFixed(1),
        y1: 28,
        x2: targetX.toFixed(1),
        y2: 58,
        stroke: "#fbbf24",
        "stroke-width": 2,
        "stroke-dasharray": "4,2",
      })
    );
    svg.appendChild(
      svgEl("text", { x: 22, y: 47, fill: "#ffffff", "font-size": 11, "font-weight": 700 },
        sc.mean_error_m.toFixed(2) + "m mean"
      )
    );
    svg.appendChild(
      svgEl("text", { x: targetX - 38, y: 71, fill: "#fbbf24", "font-size": 10, "font-weight": 700 },
        "10m Limit"
      )
    );

    // Distribution Histogram
    svg.appendChild(
      svgEl("text", { x: 14, y: 92, fill: "#cbd5e1", "font-size": 11, "font-weight": 700 },
        "GCP ERROR DISTRIBUTION (" + sc.gcp_count + " CONTROL POINTS)"
      )
    );
    const bins = Object.keys(sc.distribution_bins);
    const counts = bins.map((b) => sc.distribution_bins[b]);
    const maxCount = Math.max(1, ...counts);
    const barSlot = 74;

    bins.forEach((binLabel, idx) => {
      const cnt = counts[idx];
      const barH = Math.round((cnt / maxCount) * 68);
      const bx = 24 + idx * barSlot;
      const by = 172 - barH;
      const fill = binLabel === ">10m" ? "#ef4444" : "#38bdf8";

      svg.appendChild(
        svgEl("rect", { x: bx, y: by, width: 42, height: Math.max(3, barH), rx: 3, fill: fill })
      );
      svg.appendChild(
        svgEl("text", { x: bx + 21, y: by - 4, "text-anchor": "middle", fill: "#f8fafc", "font-size": 10, "font-weight": 700 },
          String(cnt)
        )
      );
      svg.appendChild(
        svgEl("text", { x: bx + 21, y: 190, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 10 },
          binLabel
        )
      );
    });

    host.replaceChildren(svg);

    const strip = document.getElementById("georef-metrics-summary");
    const items = [
      ["Mean Error", sc.mean_error_m.toFixed(2) + "m"],
      ["Median", sc.median_error_m.toFixed(2) + "m"],
      ["P95", sc.p95_error_m.toFixed(2) + "m"],
      ["Max Error", sc.max_error_m.toFixed(2) + "m"],
    ];
    strip.replaceChildren(
      ...items.map(([k, v]) => {
        const box = el("div", "metric-box");
        box.appendChild(el("span", null, k));
        box.appendChild(el("strong", null, v));
        return box;
      })
    );
  }

  function renderMapOverlays() {
    if (!map) return;
    const snap = currentSnapshot();
    if (!snap) return;

    Object.keys(layerGroups).forEach((k) => {
      if (layerGroups[k]) layerGroups[k].clearLayers();
    });

    const showSentinel = document.getElementById("toggle-sentinel").checked;
    const showPop = document.getElementById("toggle-pop").checked;
    const showRecheck = document.getElementById("toggle-recheck").checked;

    // 1. Sentinel Surveillance Zones & Population Overlays
    snap.surveillance_zones.forEach((zone) => {
      if (showSentinel) {
        const color = zone.extra_surveillance ? "#fbbf24" : "#38bdf8";
        const circle = L.circle([zone.center_lat, zone.center_lon], {
          radius: zone.radius_m,
          color: color,
          weight: zone.extra_surveillance ? 2.5 : 1.5,
          dashArray: zone.extra_surveillance ? "6,4" : null,
          fillOpacity: 0.08,
        });
        const popNode = el("div");
        popNode.appendChild(el("strong", null, zone.name));
        popNode.appendChild(
          el(
            "p",
            "card-meta",
            "Sentinel Risk: " + zone.risk_tier + " (" + zone.hazard_score.toFixed(2) + ") | Patrol: " + zone.patrol_interval_min + "m"
          )
        );
        circle.bindPopup(popNode);
        circle.addTo(layerGroups.sentinel);
      }

      if (showPop) {
        const dense = zone.population_density_per_km2 >= 24000;
        const popCircle = L.circle([zone.center_lat, zone.center_lon], {
          radius: zone.radius_m * 0.45,
          color: dense ? "#f87171" : "#60a5fa",
          weight: 1,
          fillColor: dense ? "#ef4444" : "#3b82f6",
          fillOpacity: dense ? 0.22 : 0.12,
        });
        const tipNode = el(
          "span",
          null,
          zone.name + " — Pop: " + zone.population_density_per_km2.toLocaleString() + "/km2"
        );
        popCircle.bindTooltip(tipNode);
        popCircle.addTo(layerGroups.population);
      }
    });

    // 2. Clickable Roads (click to block/unblock live!)
    appState.road_edges.forEach((edge) => {
      const poly = L.polyline(edge.coordinates, {
        color: edge.blocked ? "#ef4444" : "#34d399",
        weight: edge.blocked ? 5 : 3.5,
        dashArray: edge.blocked ? "8,6" : null,
        opacity: 0.9,
      });
      const tip = el(
        "span",
        null,
        edge.name + " [" + (edge.blocked ? "BLOCKED" : "CLEAR") + "] — Click to toggle"
      );
      poly.bindTooltip(tip);
      poly.on("click", () => handleToggleRoad(edge.edge_id));
      poly.addTo(layerGroups.roads);
    });

    // 3. Active Dijkstra Rescue Routes
    snap.routes.forEach((route) => {
      if (!route.reachable || !route.coordinates.length) return;
      const line = L.polyline(route.coordinates, {
        color: route.rerouted ? "#38bdf8" : "#60a5fa",
        weight: 6,
        opacity: 0.72,
      });
      const pop = el("div");
      pop.appendChild(el("strong", null, "Route -> " + route.destination_name));
      pop.appendChild(el("p", "card-meta", route.status_note));
      line.bindPopup(pop);
      line.addTo(layerGroups.routes);
    });

    // 4. Tracked Detection Pins + Georef Error Radius
    snap.detections.forEach((det) => {
      const isLow = det.confidence < 0.55;
      const pinColor = isLow ? "#fbbf24" : det.sar_damage_score >= 3 ? "#f87171" : "#38bdf8";

      L.circle([det.lat, det.lon], {
        radius: Math.max(8, det.error_radius_m * 8), // Visual ring scaled for city zoom while popup shows exact m
        color: pinColor,
        weight: 1,
        fillOpacity: 0.14,
      }).addTo(layerGroups.detections);

      const marker = L.circleMarker([det.lat, det.lon], {
        radius: 7,
        color: "#0f172a",
        weight: 2,
        fillColor: pinColor,
        fillOpacity: 0.95,
      });
      const pop = el("div");
      pop.appendChild(el("strong", null, det.track_id + " — " + det.object_class));
      pop.appendChild(
        el(
          "p",
          "card-meta",
          "SAR " + det.sar_damage_score + "/4 | Conf " + det.confidence.toFixed(2) + " | Georef +/-" + det.error_radius_m.toFixed(2) + "m"
        )
      );
      marker.bindPopup(pop);
      marker.addTo(layerGroups.detections);
    });

    // 5. Devil's Advocate GeoJSON Drone Re-Check Flight Paths
    if (showRecheck) {
      snap.challenges.forEach((chg) => {
        const gjLayer = L.geoJSON(chg.drone_recheck_geojson, {
          style: function () {
            return {
              color: "#f59e0b",
              weight: 3,
              dashArray: "6,6",
            };
          },
          pointToLayer: function (_feat, latlng) {
            return L.circleMarker(latlng, {
              radius: 5,
              color: "#f59e0b",
              fillColor: "#fbbf24",
              fillOpacity: 0.9,
            });
          },
        });
        const pop = el("div");
        pop.appendChild(el("strong", null, "UAV Re-Check Orbit: " + chg.track_id));
        pop.appendChild(el("p", "card-meta", chg.dispute_reason));
        gjLayer.bindPopup(pop);
        gjLayer.addTo(layerGroups.recheck);
      });
    }
  }

  function renderRoadsAndRoutes() {
    const snap = currentSnapshot();
    if (!snap) return;

    const roadList = document.getElementById("road-list");
    const roadNodes = appState.road_edges.map((edge) => {
      const li = el("li", "list-card");
      const left = el("div");
      left.appendChild(el("strong", null, edge.name));
      left.appendChild(
        el("p", "card-meta", edge.distance_km + " km • " + edge.travel_time_min + " min")
      );
      li.appendChild(left);

      const right = el("div", "card-actions");
      right.appendChild(
        makeBadge(edge.blocked ? "BLOCKED" : "CLEAR", edge.blocked ? "critical" : "pass")
      );
      const btn = el(
        "button",
        "btn btn-tiny " + (edge.blocked ? "btn-primary" : "btn-danger"),
        edge.blocked ? "Unblock" : "Block"
      );
      btn.type = "button";
      btn.setAttribute(
        "aria-label",
        (edge.blocked ? "Unblock " : "Block ") + edge.name + " and recalculate Dijkstra routes"
      );
      btn.addEventListener("click", () => handleToggleRoad(edge.edge_id));
      right.appendChild(btn);
      li.appendChild(right);
      return li;
    });
    roadList.replaceChildren(...roadNodes);

    const routeList = document.getElementById("route-list");
    const routeNodes = snap.routes.map((r) => {
      const li = el("li", "list-card");
      const left = el("div");
      left.appendChild(el("strong", null, r.destination_name));
      left.appendChild(el("p", "card-meta", r.status_note));
      li.appendChild(left);
      li.appendChild(
        makeBadge(
          !r.reachable ? "SEVERED" : r.rerouted ? "REROUTED" : "DIRECT",
          !r.reachable ? "critical" : r.rerouted ? "warning" : "pass"
        )
      );
      return li;
    });
    routeList.replaceChildren(...routeNodes);
  }

  function renderTriageAndSurveillance() {
    const snap = currentSnapshot();
    if (!snap) return;

    const dispByZone = {};
    snap.dispatches.forEach((d) => {
      dispByZone[d.zone_id] = d;
    });

    const triageHost = document.getElementById("triage-list");
    const triageCards = snap.triage_ranking.map((cell) => {
      const card = el("div", "stack-card");
      const top = el("div", "card-top");
      top.appendChild(el("strong", null, "#" + cell.rank + " " + cell.zone_name));
      const tierVar =
        cell.priority_tier === "CRITICAL"
          ? "critical"
          : cell.priority_tier === "HIGH"
          ? "warning"
          : "info";
      top.appendChild(makeBadge(cell.priority_tier, tierVar));
      card.appendChild(top);

      card.appendChild(
        el(
          "p",
          "card-meta",
          "Pop Density: " +
            cell.population_density_per_km2.toLocaleString() +
            "/km2 | SAR: " +
            cell.sar_damage_score +
            "/4 | Golden Hour x" +
            cell.golden_hour_decay_factor.toFixed(2)
        )
      );

      const disp = dispByZone[cell.zone_id];
      if (disp) {
        const row = el("div", "card-top");
        row.appendChild(
          el("span", "card-meta", "Unit: " + disp.unit_name + " (ETA " + disp.eta_minutes + "m)")
        );
        const dispVar =
          disp.status === "EN_ROUTE"
            ? "pass"
            : disp.status === "REROUTED"
            ? "info"
            : disp.status === "HOLD_FOR_RECHECK"
            ? "warning"
            : "critical";
        row.appendChild(makeBadge(disp.status, dispVar));
        card.appendChild(row);
      }

      const actions = el("div", "card-actions");
      const caseBtn = el("button", "btn btn-tiny btn-secondary", "Open Case File");
      caseBtn.type = "button";
      caseBtn.setAttribute("aria-label", "Open Case File for " + cell.zone_name);
      caseBtn.addEventListener("click", () => openCaseFile(cell.zone_id));
      actions.appendChild(caseBtn);
      card.appendChild(actions);

      return card;
    });
    triageHost.replaceChildren(...triageCards);

    const survHost = document.getElementById("surveillance-list");
    const survCards = snap.surveillance_zones.map((z) => {
      const card = el("div", "stack-card");
      const top = el("div", "card-top");
      top.appendChild(el("strong", null, z.name));
      top.appendChild(
        makeBadge(
          z.extra_surveillance ? "EXTRA SURVEILLANCE (" + z.patrol_interval_min + "m)" : z.risk_tier.toUpperCase(),
          z.risk_tier === "High" ? "high" : z.risk_tier === "Medium" ? "info" : "neutral"
        )
      );
      card.appendChild(top);
      card.appendChild(
        el(
          "p",
          "card-meta",
          "ML Hazard Score: " + z.hazard_score.toFixed(2) + " • " + z.sentinel_drivers.join("; ")
        )
      );
      return card;
    });
    survHost.replaceChildren(...survCards);
  }

  function renderDebateFeed() {
    const snap = currentSnapshot();
    if (!snap) return;

    const chgMap = {};
    snap.challenges.forEach((c) => {
      chgMap[c.challenge_id] = c;
    });

    const host = document.getElementById("debate-feed");
    const entries = snap.debate_feed.slice().reverse().map((entry) => {
      const card = el("article", "debate-card");
      const top = el("div", "card-top");
      top.appendChild(el("strong", null, entry.agent_name));
      const sevVar =
        entry.severity === "critical"
          ? "critical"
          : entry.severity === "warning" || entry.severity === "action"
          ? "warning"
          : "info";
      top.appendChild(makeBadge(entry.role_badge, sevVar));
      card.appendChild(top);

      card.appendChild(el("p", "card-meta", entry.message));

      const actions = el("div", "card-actions");
      if (entry.challenge_id && chgMap[entry.challenge_id]) {
        const chg = chgMap[entry.challenge_id];
        actions.appendChild(
          makeBadge(
            "STATUS: " + chg.status,
            chg.status === "OPEN" ? "warning" : chg.status === "RECHECK_TASKED" ? "info" : "pass"
          )
        );
        if (chg.status === "OPEN") {
          const btnRecheck = el("button", "btn btn-tiny btn-warning", "Task Drone Re-Check");
          btnRecheck.type = "button";
          btnRecheck.setAttribute("aria-label", "Task Drone Re-Check for " + chg.track_id);
          btnRecheck.addEventListener("click", () =>
            handleCommanderDecision(chg.challenge_id, "approve_recheck")
          );
          actions.appendChild(btnRecheck);

          const btnOverride = el("button", "btn btn-tiny btn-primary", "Override & Dispatch");
          btnOverride.type = "button";
          btnOverride.setAttribute("aria-label", "Override Devil's Advocate and Dispatch for " + chg.track_id);
          btnOverride.addEventListener("click", () =>
            handleCommanderDecision(chg.challenge_id, "override_dispatch")
          );
          actions.appendChild(btnOverride);
        }
      }
      if (entry.zone_id) {
        const btnCase = el("button", "btn btn-tiny btn-secondary", "Open Case File");
        btnCase.type = "button";
        btnCase.setAttribute("aria-label", "Open Case File for zone " + entry.zone_id);
        btnCase.addEventListener("click", () => openCaseFile(entry.zone_id));
        actions.appendChild(btnCase);
      }
      if (actions.childNodes.length > 0) {
        card.appendChild(actions);
      }
      return card;
    });

    host.replaceChildren(...entries);
  }

  function openCaseFile(zoneId) {
    const snap = currentSnapshot();
    if (!snap) return;
    const cf = snap.case_files.find((c) => c.zone_id === zoneId);
    if (!cf) return;

    document.getElementById("case-dialog-title").textContent = "Case File: " + cf.zone_name;
    const body = document.getElementById("case-dialog-body");
    const items = [];

    const summaryCard = el("div", "stack-card");
    summaryCard.appendChild(
      el(
        "p",
        "card-meta",
        "Disaster: " +
          cf.disaster_type.toUpperCase() +
          " | SAR Score: " +
          cf.sar_damage_score +
          "/4 | Pop Density: " +
          cf.population_density_per_km2.toLocaleString() +
          "/km2 | Confidence: " +
          cf.confidence.toFixed(2)
      )
    );
    summaryCard.appendChild(el("p", null, cf.evidence_summary));
    summaryCard.appendChild(el("p", "card-meta", "Dispatch: " + cf.recommended_dispatch));
    summaryCard.appendChild(el("p", "card-meta", "Routing: " + cf.route_summary));
    items.push(summaryCard);

    const chainCard = el("div", "stack-card");
    chainCard.appendChild(el("strong", null, "8-Agent Reasoning Chain"));
    const ul = el("ul", "compact-list");
    cf.agent_reasoning_chain.forEach((step) => {
      const li = el("li", "card-meta");
      const strong = el("strong", null, step.agent + ": ");
      li.appendChild(strong);
      li.appendChild(document.createTextNode(step.summary));
      ul.appendChild(li);
    });
    chainCard.appendChild(ul);
    items.push(chainCard);

    if (cf.disputes.length > 0) {
      const dispCard = el("div", "stack-card");
      dispCard.appendChild(el("strong", null, "Recorded Devil's Advocate Disputes"));
      cf.disputes.forEach((d) => {
        dispCard.appendChild(
          el("p", "card-meta", "[" + d.status + "] " + d.dispute_reason)
        );
      });
      items.push(dispCard);
    }

    body.replaceChildren(...items);
    const dlg = document.getElementById("case-file-dialog");
    lastFocusedBeforeDialog = document.activeElement;
    if (typeof dlg.showModal === "function") {
      if (!dlg.open) dlg.showModal();
    } else {
      dlg.setAttribute("open", "true");
    }
    const closeBtn = document.getElementById("btn-close-dialog");
    if (closeBtn) closeBtn.focus();
  }

  function closeCaseDialog() {
    const dlg = document.getElementById("case-file-dialog");
    if (!dlg) return;
    if (typeof dlg.close === "function") {
      if (dlg.open) dlg.close();
    } else {
      dlg.removeAttribute("open");
    }
    if (lastFocusedBeforeDialog && typeof lastFocusedBeforeDialog.focus === "function") {
      lastFocusedBeforeDialog.focus();
    }
    lastFocusedBeforeDialog = null;
  }

  function renderAll() {
    renderHeaderAndNav();
    renderUavPreview();
    renderGeorefScorecard();
    renderRoadsAndRoutes();
    renderTriageAndSurveillance();
    renderDebateFeed();
    renderMapOverlays();
  }

  async function fetchState(timestep) {
    if (stateFetchController) stateFetchController.abort();
    stateFetchController = typeof AbortController !== "undefined" ? new AbortController() : null;
    const url = timestep ? "/api/state?timestep=" + encodeURIComponent(timestep) : "/api/state";
    try {
      const resp = await fetch(
        url,
        stateFetchController ? { signal: stateFetchController.signal } : undefined
      );
      if (!resp.ok) throw new Error("Failed to fetch state");
      appState = await resp.json();
      const idx = appState.timestep_labels.indexOf(appState.active_timestep);
      activeStepIndex = idx >= 0 ? idx : 2;
      renderAll();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      throw err;
    }
  }

  async function handleScenarioSwitch(scenarioName) {
    const resp = await fetch("/api/scenario/" + encodeURIComponent(scenarioName), {
      method: "POST",
    });
    if (!resp.ok) return;
    appState = await resp.json();
    const idx = appState.timestep_labels.indexOf(appState.active_timestep);
    activeStepIndex = idx >= 0 ? idx : 2;
    renderAll();
  }

  async function handleToggleRoad(edgeId) {
    const resp = await fetch("/api/roads/" + encodeURIComponent(edgeId) + "/toggle", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ reason: "Commander map toggle" }),
    });
    if (!resp.ok) return;
    const data = await resp.json();
    const snap = currentSnapshot();
    if (!appState || !snap) {
      await fetchState();
      return;
    }
    appState.road_edges = data.road_edges;
    snap.routes = data.routes;
    snap.dispatches = data.dispatches;
    snap.case_files = data.case_files;
    snap.debate_feed.push(data.debate_entry);
    renderRoadsAndRoutes();
    renderTriageAndSurveillance();
    renderDebateFeed();
    renderMapOverlays();
  }

  async function handleCommanderDecision(challengeId, action) {
    const resp = await fetch("/api/decisions/" + encodeURIComponent(challengeId), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action: action }),
    });
    if (!resp.ok) return;
    const data = await resp.json();
    const snap = currentSnapshot();
    if (!appState || !snap) {
      await fetchState();
      return;
    }
    snap.challenges = snap.challenges.map((c) =>
      c.challenge_id === data.challenge.challenge_id ? data.challenge : c
    );
    snap.dispatches = data.dispatches;
    snap.case_files = data.case_files;
    snap.debate_feed.push(data.debate_entry);
    renderTriageAndSurveillance();
    renderDebateFeed();
    renderMapOverlays();
  }

  async function handleUploadSubmit(evt) {
    evt.preventDefault();
    const fileInput = document.getElementById("uav-file-input");
    const statusEl = document.getElementById("upload-status");
    if (!fileInput.files || !fileInput.files.length) {
      statusEl.textContent = "Please select a .jpg, .jpeg, or .png UAV frame.";
      return;
    }

    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    fd.append("lat", document.getElementById("tel-lat").value);
    fd.append("lon", document.getElementById("tel-lon").value);
    fd.append("altitude_m", document.getElementById("tel-alt").value);
    fd.append("pitch_deg", document.getElementById("tel-pitch").value);

    statusEl.textContent = "Running Sentinel classification & NumPy georeferencing...";
    try {
      const resp = await fetch("/api/analyze", { method: "POST", body: fd });
      const data = await resp.json();
      if (!resp.ok) {
        statusEl.textContent = "Rejected: " + (data.detail || "Invalid upload");
        return;
      }
      appState = data.state;
      statusEl.textContent =
        "Classified as " +
        data.classification.disaster_type.toUpperCase() +
        " (" +
        (data.classification.confidence * 100).toFixed(0) +
        "% conf, source: " +
        data.classification.classifier_source +
        ").";
      renderAll();
    } catch (_err) {
      statusEl.textContent = "Network error analyzing uploaded frame.";
    }
  }

  async function submitBriefing(queryText) {
    const out = document.getElementById("briefing-output");
    out.textContent = "Querying First Hour tactical state...";
    try {
      const resp = await fetch("/api/briefing", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: queryText }),
      });
      const data = await resp.json();
      if (!resp.ok) {
        out.textContent = "Query blocked: " + (data.detail || "Invalid briefing query");
        return;
      }
      const head = el("strong", null, data.headline + ": ");
      out.replaceChildren(head, document.createTextNode(data.answer));

      if (speakEnabled && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
        const utt = new SpeechSynthesisUtterance(data.voice_summary);
        utt.rate = 1.05;
        window.speechSynthesis.speak(utt);
      }
    } catch (_err) {
      out.textContent = "Unable to retrieve briefing right now.";
    }
  }

  function setupVoiceMic() {
    const btnMic = document.getElementById("btn-mic");
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      btnMic.addEventListener("click", () => {
        document.getElementById("briefing-output").textContent =
          "Web Speech recognition is not supported in this browser; type or click a quick briefing prompt.";
      });
      return;
    }

    const rec = new SpeechRec();
    rec.lang = "en-IN";
    rec.interimResults = false;
    rec.maxAlternatives = 1;

    btnMic.addEventListener("click", () => {
      document.getElementById("briefing-output").textContent = "Listening for voice command...";
      rec.start();
    });

    rec.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      document.getElementById("briefing-input").value = transcript;
      submitBriefing(transcript);
    };

    rec.onerror = () => {
      document.getElementById("briefing-output").textContent =
        "Voice capture could not complete; use text briefing input.";
    };
  }

  function wireControls() {
    document.querySelectorAll(".btn-scenario").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sc = btn.getAttribute("data-scenario");
        if (sc) handleScenarioSwitch(sc);
      });
    });

    const slider = document.getElementById("time-slider");
    slider.addEventListener("input", async () => {
      activeStepIndex = Number(slider.value);
      slider.setAttribute("aria-valuenow", String(activeStepIndex));
      if (!appState) return;
      const stepLabel = appState.timestep_labels[activeStepIndex];
      const targetSnap = appState.snapshots[activeStepIndex];
      const elapsed = targetSnap ? targetSnap.elapsed_minutes : activeStepIndex * 15;
      slider.setAttribute("aria-valuetext", stepLabel + " (" + elapsed + " minutes elapsed)");
      await fetchState(stepLabel);
    });

    document.getElementById("toggle-bhuvan").addEventListener("change", (evt) => {
      if (!map || !bhuvanLayer) return;
      if (evt.target.checked) {
        bhuvanLayer.addTo(map);
      } else {
        map.removeLayer(bhuvanLayer);
      }
    });

    ["toggle-sentinel", "toggle-pop", "toggle-recheck"].forEach((id) => {
      document.getElementById(id).addEventListener("change", renderMapOverlays);
    });

    document.getElementById("upload-form").addEventListener("submit", handleUploadSubmit);

    document.getElementById("briefing-form").addEventListener("submit", (evt) => {
      evt.preventDefault();
      const val = document.getElementById("briefing-input").value.trim();
      if (val) submitBriefing(val);
    });

    document.querySelectorAll(".btn-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const q = btn.getAttribute("data-query");
        if (q) {
          document.getElementById("briefing-input").value = q;
          submitBriefing(q);
        }
      });
    });

    const speakBtn = document.getElementById("btn-voice-speak");
    speakBtn.addEventListener("click", () => {
      speakEnabled = !speakEnabled;
      speakBtn.setAttribute("aria-pressed", speakEnabled ? "true" : "false");
      speakBtn.textContent = speakEnabled ? "Voice Readout: ON" : "Voice Readout: OFF";
      if (!speakEnabled && "speechSynthesis" in window) {
        window.speechSynthesis.cancel();
      }
    });

    document.getElementById("btn-close-dialog").addEventListener("click", closeCaseDialog);

    const dlg = document.getElementById("case-file-dialog");
    dlg.addEventListener("keydown", (evt) => {
      if (evt.key === "Escape") {
        evt.preventDefault();
        closeCaseDialog();
        return;
      }
      if (evt.key === "Tab") {
        const focusable = Array.from(
          dlg.querySelectorAll(
            'button:not([disabled]), [href], input:not([disabled]), select:not([disabled]), textarea:not([disabled]), [tabindex]:not([tabindex="-1"])'
          )
        );
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (evt.shiftKey && document.activeElement === first) {
          evt.preventDefault();
          last.focus();
        } else if (!evt.shiftKey && document.activeElement === last) {
          evt.preventDefault();
          first.focus();
        }
      }
    });
    dlg.addEventListener("cancel", (evt) => {
      evt.preventDefault();
      closeCaseDialog();
    });

    setupVoiceMic();
  }

  document.addEventListener("DOMContentLoaded", () => {
    initMap();
    wireControls();
    fetchState().catch(() => {
      document.getElementById("scenario-description").textContent =
        "Could not connect to First Hour backend API.";
    });
  });
})();
