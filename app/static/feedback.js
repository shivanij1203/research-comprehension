// "Was this helpful?" under an answer. Sends one rating per answer to /api/feedback.
import { esc } from "/static/md.js";

/** Markup for the rating row; empty when the answer has no event id (e.g. the built-in example). */
export function feedbackHTML(eventId) {
  if (!eventId) return "";
  return `<div class="rate" data-event="${esc(eventId)}">Was this helpful?
    <button type="button" data-helpful="true">Yes</button><button type="button" data-helpful="false">No</button></div>`;
}

/** Wire clicks on any rating row inside root. */
export function wireFeedback(root) {
  root.addEventListener("click", async (e) => {
    const button = e.target.closest("[data-helpful]");
    const row = button && button.closest("[data-event]");
    if (!row) return;
    row.querySelectorAll("button").forEach((b) => { b.disabled = true; });
    try {
      const res = await fetch("/api/feedback", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: row.dataset.event, helpful: button.dataset.helpful === "true" }) });
      row.textContent = res.ok ? "Thanks, noted." : "Couldn't save that rating.";
    } catch {
      row.textContent = "Couldn't save that rating.";
    }
  });
}
