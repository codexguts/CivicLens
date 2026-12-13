/**
 * Modern Leaflet map utilities for CivicLens.
 * Uses OpenStreetMap tiles with Day/Night CSS basemap styling.
 */

window.CivicMap = (function () {
  const STATUS_COLORS = {
    "Pending": "#64748B",
    "Under Review": "#F59E0B",
    "In Progress": "#60A5FA",
    "Pending Verification": "#60A5FA",
    "Awaiting Citizen Confirmation": "#06C6E8",
    "Verification Failed": "#EF4444",
    "Manual Review Required": "#F59E0B",
    "Reopened": "#F97316",
    "Resolved": "#34D399",
    "Rejected": "#64748B",
  };

  const OSM_TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
  const TILE_ATTRIBUTION =
    '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

  function attachThemeTiles(map) {
    return L.tileLayer(OSM_TILES, {
      attribution: TILE_ATTRIBUTION,
      maxZoom: 19,
    }).addTo(map);
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function createStatusIcon(status, category) {
    const color = STATUS_COLORS[status] || "#64748B";
    return L.divIcon({
      className: "cl-custom-marker",
      html: `<div title="${escapeHtml(category)} — ${escapeHtml(status)}" style="
        width:22px;
        height:22px;
        border-radius:9999px;
        background:${color};
        border:2.5px solid #FFFFFF;
        box-shadow:0 3px 10px rgba(15,27,51,0.34);
        transform:translate(-50%,-50%);
      "></div>`,
      iconSize: null,
      iconAnchor: [0, 0],
    });
  }

  function ensureOverlayBadge(mapEl) {
    const parent = mapEl.parentElement;
    if (!parent) return null;
    if (!parent.classList.contains("cl-map-wrapper")) {
      parent.classList.add("cl-map-wrapper");
    }
    let badge = parent.querySelector(".cl-map-overlay");
    if (!badge) {
      badge = document.createElement("div");
      badge.className = "cl-map-overlay";
      parent.appendChild(badge);
    }
    return badge;
  }

  function initIssueMap(containerId, options = {}) {
    const el = document.getElementById(containerId);
    if (!el || typeof L === "undefined") return null;

    const defaultCenter = options.center || [12.9716, 77.5946];
    const defaultZoom = options.zoom || 13;

    const map = L.map(containerId, {
      scrollWheelZoom: options.scrollWheelZoom ?? false,
      zoomControl: true,
    }).setView(defaultCenter, defaultZoom);

    attachThemeTiles(map);

    const markersLayer = L.layerGroup().addTo(map);
    const overlayBadge = ensureOverlayBadge(el);

    function setOverlay(html, visible) {
      if (!overlayBadge) return;
      overlayBadge.innerHTML = html;
      overlayBadge.classList.toggle("visible", Boolean(visible));
    }

    async function loadMarkers(filters = {}) {
      setOverlay(
        `<span class="spinner-border spinner-border-sm text-primary" role="status" aria-hidden="true"></span> Loading issues...`,
        true
      );

      const params = new URLSearchParams();
      if (filters.category) params.set("category", filters.category);
      if (filters.status) params.set("status", filters.status);
      if (filters.q) params.set("q", filters.q);
      if (filters.include_rejected) params.set("include_rejected", "1");

      try {
        const resp = await fetch(`/api/reports/map?${params.toString()}`);
        if (!resp.ok) {
          setOverlay(`Could not load map markers.`, true);
          return [];
        }
        const data = await resp.json();
        const reports = data.reports || [];

        markersLayer.clearLayers();
        const bounds = [];

        reports.forEach((item) => {
          const marker = L.marker([item.latitude, item.longitude], {
            icon: createStatusIcon(item.status, item.category),
          });

          const demoTag = item.is_demo
            ? `<span class="badge bg-secondary ms-1">Demo</span>`
            : "";

          const detailUrl = options.adminLinks
            ? `/admin/reports/${encodeURIComponent(item.complaint_id)}`
            : `/issues/${encodeURIComponent(item.complaint_id)}`;

          const statusColor = STATUS_COLORS[item.status] || "#64748B";
          marker.bindPopup(`
            <div style="min-width:220px;">
              <div class="fw-bold mb-1" style="font-size:14px;">${escapeHtml(item.title)} ${demoTag}</div>
              <div class="small mb-2" style="opacity:0.78;">${escapeHtml(item.category)}</div>
              <div class="d-flex align-items-center justify-content-between small mb-2">
                <span style="display:inline-flex;align-items:center;gap:6px;font-weight:600;">
                  <span style="width:8px;height:8px;border-radius:50%;background:${statusColor};display:inline-block;"></span>
                  ${escapeHtml(item.status)}
                </span>
                <span>${escapeHtml(item.support_count)} me too</span>
              </div>
              <div class="small mb-2" style="opacity:0.75;">
                ${escapeHtml(item.complaint_id)} &middot; ${escapeHtml(item.created_at)}
              </div>
              <a href="${detailUrl}" class="btn btn-cl-primary btn-sm w-100">View Details &rarr;</a>
            </div>
          `);
          marker.addTo(markersLayer);
          bounds.push([item.latitude, item.longitude]);
        });

        if (bounds.length > 0 && options.fitBounds !== false) {
          map.fitBounds(bounds, { padding: [36, 36], maxZoom: 15 });
        }

        if (reports.length === 0) {
          setOverlay(`No reported issues match these filters`, true);
        } else {
          setOverlay(`${reports.length} issue${reports.length === 1 ? "" : "s"} plotted`, true);
        }

        if (typeof options.onLoaded === "function") {
          options.onLoaded(reports);
        }
        return reports;
      } catch (_err) {
        setOverlay(`Network error loading map markers`, true);
        return [];
      }
    }

    function locateUser(onLocated, statusEl = null) {
      const notify = (msg, isError) => {
        if (statusEl) {
          statusEl.textContent = msg;
          statusEl.className = `small mt-1 ${isError ? "text-warning" : "text-success"}`;
        } else if (isError) {
          alert(msg);
        }
      };

      if (!navigator.geolocation) {
        notify("Geolocation is not supported by your browser. Please click the map to choose a location.", true);
        return;
      }
      if (statusEl) {
        statusEl.textContent = "Requesting your current location...";
        statusEl.className = "small mt-1 text-primary";
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          const { latitude, longitude } = pos.coords;
          map.setView([latitude, longitude], 15);
          L.circleMarker([latitude, longitude], {
            radius: 8,
            color: "#0B7F6E",
            fillColor: "#2DD4BF",
            fillOpacity: 0.55,
          })
            .addTo(map)
            .bindPopup("Your current location");
          notify("Centered map on your current location.", false);
          if (typeof onLocated === "function") onLocated(latitude, longitude);
        },
        () => {
          notify("Location permission denied or unavailable. You can click the map manually.", true);
        },
        { enableHighAccuracy: true, timeout: 8000 }
      );
    }

    return { map, markersLayer, loadMarkers, locateUser };
  }

  return { initIssueMap, attachThemeTiles, STATUS_COLORS };
})();
