import { useEffect, useMemo, useRef, useState } from "react";
import { ChevronDown } from "lucide-react";
import type { TickerItem } from "./AppShell";

export function filterTickers(tickers: TickerItem[], query: string): TickerItem[] {
  const q = query.trim().toLocaleLowerCase("tr-TR");
  if (!q) return tickers;

  const prefix: TickerItem[] = [];
  const codeSub: TickerItem[] = [];
  const sectorSub: TickerItem[] = [];

  for (const item of tickers) {
    const code = item.code.toLocaleLowerCase("tr-TR");
    const sector = item.sector.toLocaleLowerCase("tr-TR");
    if (code.startsWith(q)) {
      prefix.push(item);
    } else if (code.includes(q)) {
      codeSub.push(item);
    } else if (sector.includes(q)) {
      sectorSub.push(item);
    }
  }
  return [...prefix, ...codeSub, ...sectorSub];
}

interface TickerComboboxProps {
  id: string;
  tickers: TickerItem[];
  value: string;
  onSelect: (code: string) => void;
}

export function TickerCombobox({ id, tickers, value, onSelect }: TickerComboboxProps) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [highlighted, setHighlighted] = useState(0);

  const selectedItem = useMemo(
    () => tickers.find((t) => t.code === value),
    [tickers, value]
  );

  const displayLabel = selectedItem ? `${selectedItem.code} · ${selectedItem.sector}` : value;
  const filtered = useMemo(() => filterTickers(tickers, query), [tickers, query]);

  useEffect(() => {
    setHighlighted(0);
  }, [query, open]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        setOpen(false);
        setQuery("");
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const commit = (code: string) => {
    onSelect(code);
    setOpen(false);
    setQuery("");
    inputRef.current?.blur();
  };

  return (
    <div className="combobox-wrap" ref={wrapRef}>
      <input
        ref={inputRef}
        id={id}
        type="text"
        role="combobox"
        aria-expanded={open}
        aria-controls={`${id}-listbox`}
        aria-autocomplete="list"
        autoComplete="off"
        className="combobox-input"
        placeholder="Hisse veya sektör yazın..."
        value={open ? query : displayLabel}
        onFocus={() => {
          setOpen(true);
          setQuery("");
        }}
        onChange={(e) => {
          setQuery(e.target.value);
          if (!open) setOpen(true);
        }}
        onKeyDown={(e) => {
          if (e.key === "ArrowDown") {
            e.preventDefault();
            if (!open) {
              setOpen(true);
            } else if (filtered.length > 0) {
              setHighlighted((h) => (h + 1) % filtered.length);
            }
          } else if (e.key === "ArrowUp") {
            e.preventDefault();
            if (filtered.length > 0) {
              setHighlighted((h) => (h - 1 + filtered.length) % filtered.length);
            }
          } else if (e.key === "Enter") {
            e.preventDefault();
            const pick = filtered[highlighted] ?? filtered[0];
            if (pick) commit(pick.code);
          } else if (e.key === "Escape") {
            setOpen(false);
            setQuery("");
            inputRef.current?.blur();
          }
        }}
      />
      <button
        type="button"
        className="combobox-chevron"
        tabIndex={-1}
        aria-label="Hisse listesini aç veya kapat"
        onMouseDown={(e) => {
          e.preventDefault();
          if (open) {
            setOpen(false);
            setQuery("");
            inputRef.current?.blur();
          } else {
            setOpen(true);
            setQuery("");
            inputRef.current?.focus();
          }
        }}
      >
        <ChevronDown size={15} />
      </button>

      {open && (
        <div id={`${id}-listbox`} role="listbox" className="combobox-popover">
          {filtered.length === 0 ? (
            <div className="combobox-empty">Eşleşen hisse bulunamadı</div>
          ) : (
            filtered.map((item, idx) => (
              <button
                key={item.code}
                type="button"
                role="option"
                aria-selected={item.code === value}
                className={`combobox-option ${item.code === value ? "selected" : ""} ${idx === highlighted ? "highlighted" : ""}`}
                onMouseEnter={() => setHighlighted(idx)}
                onMouseDown={(e) => {
                  e.preventDefault();
                  commit(item.code);
                }}
              >
                <span className="combobox-code">{item.code}</span>
                <span className="combobox-sector">{item.sector}</span>
              </button>
            ))
          )}
        </div>
      )}
    </div>
  );
}
