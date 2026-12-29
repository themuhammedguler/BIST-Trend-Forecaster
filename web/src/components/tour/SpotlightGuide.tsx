import { useEffect } from "react";
import { ChevronLeft, ChevronRight, X } from "lucide-react";
import type { TourStep } from "./tourSteps";

interface SpotlightGuideProps {
  steps: TourStep[];
  activeIndex: number | null;
  onChangeIndex: (next: number | null) => void;
  onActivateSubTab?: (subTab: string) => void;
}

export function SpotlightGuide({
  steps,
  activeIndex,
  onChangeIndex,
  onActivateSubTab
}: SpotlightGuideProps) {
  useEffect(() => {
    if (activeIndex === null) return;
    const step = steps[activeIndex];
    if (!step) return;

    if (step.subTab && onActivateSubTab) {
      onActivateSubTab(step.subTab);
    }

    let highlightedEl: Element | null = null;
    const rafId = requestAnimationFrame(() => {
      setTimeout(() => {
        const el = document.querySelector(`[data-tour-id="${step.targetId}"]`);
        if (el) {
          highlightedEl = el;
          el.classList.add("tour-spotlight-active");
          el.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }, 60);
    });

    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onChangeIndex(null);
      if (e.key === "ArrowRight" && activeIndex < steps.length - 1) onChangeIndex(activeIndex + 1);
      if (e.key === "ArrowLeft" && activeIndex > 0) onChangeIndex(activeIndex - 1);
    };
    window.addEventListener("keydown", onKey);

    return () => {
      cancelAnimationFrame(rafId);
      window.removeEventListener("keydown", onKey);
      if (highlightedEl) {
        highlightedEl.classList.remove("tour-spotlight-active");
      }
      document
        .querySelectorAll(".tour-spotlight-active")
        .forEach((node) => node.classList.remove("tour-spotlight-active"));
    };
  }, [activeIndex, steps, onChangeIndex, onActivateSubTab]);

  if (activeIndex === null || !steps[activeIndex]) {
    return null;
  }

  const step = steps[activeIndex];
  const isFirst = activeIndex === 0;
  const isLast = activeIndex === steps.length - 1;

  return (
    <div className="tour-popover" role="dialog" aria-label="Etkileşimli İpucu Rehberi">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          marginBottom: 8
        }}
      >
        <span
          style={{
            background: "var(--accent-bg)",
            color: "var(--accent-primary)",
            border: "1px solid var(--accent-primary)",
            borderRadius: 6,
            padding: "2px 8px",
            fontSize: "0.74rem",
            fontWeight: 800
          }}
        >
          İpucu {activeIndex + 1} / {steps.length}
        </span>
        <button
          type="button"
          className="btn btn-compact"
          onClick={() => onChangeIndex(null)}
          aria-label="Rehberi kapat"
        >
          <X size={14} />
        </button>
      </div>
      <div style={{ fontWeight: 700, fontSize: "0.94rem", marginBottom: 4 }}>{step.title}</div>
      <p style={{ margin: "0 0 12px 0", fontSize: "0.82rem", color: "var(--text-secondary)", lineHeight: 1.45 }}>
        {step.description}
      </p>
      <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
        <button
          type="button"
          className="btn btn-compact"
          disabled={isFirst}
          onClick={() => onChangeIndex(activeIndex - 1)}
          style={{ opacity: isFirst ? 0.45 : 1 }}
        >
          <ChevronLeft size={14} />
          Önceki
        </button>
        {isLast ? (
          <button
            type="button"
            className="btn btn-compact btn-primary"
            onClick={() => onChangeIndex(null)}
          >
            Tamamla
          </button>
        ) : (
          <button
            type="button"
            className="btn btn-compact btn-primary"
            onClick={() => onChangeIndex(activeIndex + 1)}
          >
            Sonraki
            <ChevronRight size={14} />
          </button>
        )}
      </div>
    </div>
  );
}
