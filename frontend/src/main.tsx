import "@fontsource-variable/instrument-sans";
import "@fontsource-variable/jetbrains-mono";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter } from "react-router";
import { App } from "./App";
import { ApiError, takeKey } from "./api";
import { startTheme } from "./theme";
import "./styles.css";

takeKey();
startTheme();

const client = new QueryClient({
  defaultOptions: {
    queries: {
      // An answer of the server that says no stays a no. Only a lost connection is tried again.
      retry: (times, error) => error instanceof ApiError && error.code === 0 && times < 2,
    },
  },
});

createRoot(document.getElementById("root") as HTMLElement).render(
  <StrictMode>
    <QueryClientProvider client={client}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </StrictMode>,
);
