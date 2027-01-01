const DASH = "–";

export function usd(amount: number | null | undefined): string {
  if (amount == null) return DASH;
  if (amount !== 0 && Math.abs(amount) < 0.01) return `$${amount.toFixed(4)}`;
  return `$${amount.toFixed(2)}`;
}

export function time(seconds: number | null | undefined): string {
  if (seconds == null) return DASH;
  if (seconds < 1) return "< 1 s";
  if (seconds < 60) return `${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 60) return `${minutes} min`;
  const rest = minutes % 60;
  return rest ? `${Math.floor(minutes / 60)} h ${rest} min` : `${minutes / 60} h`;
}

export function number(value: number | null | undefined, digits = 4): string {
  return value == null ? DASH : value.toFixed(digits);
}

export function gain(value: number | null | undefined, digits = 4): string {
  if (value == null) return DASH;
  return `${value > 0 ? "+" : value < 0 ? "−" : ""}${Math.abs(value).toFixed(digits)}`;
}

export function count(many: number, one: string, more = `${one}s`): string {
  return `${many.toLocaleString("en")} ${many === 1 ? one : more}`;
}

export function day(at: string | null | undefined): string {
  if (!at) return DASH;
  return new Date(at).toLocaleString("en-GB", {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}

export function capital(text: string): string {
  return text.charAt(0).toUpperCase() + text.slice(1);
}

/** A GPU backend, by where it is. */
export function gpu(backend: string): string {
  return backend === "local" ? "this machine" : backend;
}

/** Whether a word such as "P12" names a try, which has a page. */
export function tryName(text: string): string | null {
  if (/^baseline$/i.test(text)) return "baseline";
  return /^P\d+$/.test(text) ? text : null;
}
