const API_BASE = "";
const GET_CACHE_TTL_MS = 45_000;
const getCache = new Map<string, { ts: number; data: unknown }>();
const inFlight = new Map<string, Promise<unknown>>();

export function clearApiCache(): void {
  getCache.clear();
}

export async function apiGet<T>(path: string, headers?: Record<string, string>): Promise<T> {
  const bypass =
    Boolean(headers && Object.keys(headers).length > 0) ||
    path.includes("refresh=true") ||
    path.includes("refresh_health=true");

  if (!bypass) {
    const hit = getCache.get(path);
    if (hit && Date.now() - hit.ts < GET_CACHE_TTL_MS) {
      return hit.data as T;
    }
    const existing = inFlight.get(path);
    if (existing) {
      return existing as Promise<T>;
    }
  }

  const req = (async () => {
    const res = await fetch(`${API_BASE}${path}`, {
      method: "GET",
      headers: {
        Accept: "application/json",
        ...headers
      }
    });
    if (!res.ok) {
      let msg = `HTTP ${res.status}`;
      try {
        const err = await res.json();
        if (err?.detail) msg = String(err.detail);
      } catch {
        // ignore
      }
      throw new Error(msg);
    }
    const data = (await res.json()) as T;
    if (!bypass) {
      if (getCache.size >= 80) getCache.clear();
      getCache.set(path, { ts: Date.now(), data });
    }
    return data;
  })();

  if (!bypass) {
    inFlight.set(path, req);
    req.finally(() => inFlight.delete(path));
  }
  return req;
}

export async function apiPost<T>(path: string, body: unknown): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Accept: "application/json"
    },
    body: JSON.stringify(body)
  });
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      if (err?.detail) msg = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(msg);
  }
  return (await res.json()) as T;
}

export function trackPageView(view: string): void {
  const payload = {
    path: window.location.pathname || "/",
    view,
    referrer: document.referrer || null
  };
  fetch(`${API_BASE}/api/v1/analytics/event`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    keepalive: true
  }).catch(() => {
    // Analitik hatası kullanıcı deneyimini etkilemez
  });
}
