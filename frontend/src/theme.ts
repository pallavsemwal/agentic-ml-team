import { useSyncExternalStore } from "react";

const KEPT = "mlteam-theme";
const system = typeof matchMedia === "function" ? matchMedia("(prefers-color-scheme: dark)") : null;
const listeners = new Set<() => void>();

const isDark = () => {
  const chosen = localStorage.getItem(KEPT);
  return chosen ? chosen === "dark" : Boolean(system?.matches);
};

function apply(): void {
  document.documentElement.dataset.theme = isDark() ? "dark" : "light";
  for (const tell of listeners) tell();
}

/** Before anything is drawn. Without a choice of the user, it follows the system. */
export function startTheme(): void {
  apply();
  system?.addEventListener("change", apply);
}

export function useTheme() {
  const dark = useSyncExternalStore((tell) => {
    listeners.add(tell);
    return () => listeners.delete(tell);
  }, isDark);
  return {
    dark,
    toggle: () => {
      localStorage.setItem(KEPT, dark ? "light" : "dark");
      apply();
    },
  };
}
