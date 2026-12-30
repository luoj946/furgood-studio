/**
 * FurGood Embeddable Widget (widget.js)
 * Zero-server-cost drop-in add-on for PetFinder.my or shelter websites.
 * Usage: <div id="furgood-widget" data-pet-name="Mochi" data-risk="0.68" data-target-rm="410"></div>
 *        <script src="widget.js"></script>
 */
(function () {
  const el = document.getElementById("furgood-widget");
  if (!el) return;
  const escHtml = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const rawName = el.dataset.petName || "Rescue Pet";
  const name = escHtml(rawName);
  const jsName = rawName.replace(/\\/g, "\\\\").replace(/'/g, "\\'");
  const risk = parseFloat(el.dataset.risk || "0.62");
  const target = parseFloat(el.dataset.targetRm || "380");
  const raised = parseFloat(el.dataset.raisedRm || "115");
  const pct = Math.min(100, Math.round((raised / target) * 100));
  const match = risk >= 0.42;

  el.innerHTML = `
    <div style="font-family:system-ui,-apple-system,sans-serif;max-width:360px;border:1px solid #e2e8f0;border-radius:14px;padding:16px;background:#fff;box-shadow:0 4px 16px rgba(15,23,42,.06);">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <span style="font-weight:700;font-size:15px;color:#0f172a;">FurGood Care Fund · ${name}</span>
        ${match ? '<span style="background:#fef3c7;color:#92400e;font-size:11px;font-weight:700;padding:3px 8px;border-radius:999px;">2x Sponsor Match</span>' : ''}
      </div>
      <div style="font-size:12px;color:#475569;margin-bottom:10px;">
        AI Urgency Score: <b>${Math.round(risk * 100)}%</b> long-stay risk · Audited care target <b>RM ${target}</b>
      </div>
      <div style="background:#f1f5f9;height:8px;border-radius:999px;overflow:hidden;margin-bottom:6px;">
        <div style="background:#0d9488;height:100%;width:${pct}%;"></div>
      </div>
      <div style="display:flex;justify-content:space-between;font-size:12px;color:#64748b;margin-bottom:12px;">
        <span>RM ${raised} raised (${pct}%)</span>
        <span>Server cost: $0.00</span>
      </div>
      <div style="display:flex;gap:8px;">
        <button onclick="alert('[SIMULATED SANDBOX] RM 5 FPX/DuitNow pledge for ${jsName} -> ' + (${match} ? 'RM 10 with 2x Sponsor Match!' : 'RM 5 credited!'))" style="flex:1;padding:8px;border:none;border-radius:8px;background:#0d9488;color:#fff;font-weight:600;cursor:pointer;">RM 5</button>
        <button onclick="alert('[SIMULATED SANDBOX] RM 15 FPX/DuitNow pledge for ${jsName} -> ' + (${match} ? 'RM 30 with 2x Sponsor Match!' : 'RM 15 credited!'))" style="flex:1;padding:8px;border:none;border-radius:8px;background:#0f766e;color:#fff;font-weight:600;cursor:pointer;">RM 15</button>
        <button onclick="alert('[SIMULATED SANDBOX] RM 30 FPX/DuitNow pledge for ${jsName} -> ' + (${match} ? 'RM 60 with 2x Sponsor Match!' : 'RM 30 credited!'))" style="flex:1;padding:8px;border:none;border-radius:8px;background:#115e59;color:#fff;font-weight:600;cursor:pointer;">RM 30</button>
      </div>
      <div style="font-size:10px;color:#94a3b8;margin-top:8px;text-align:center;">
        Sandbox Demo · No real charges · Protected by FurGood Anti-Abuse Guardrails
      </div>
    </div>
  `;
})();
