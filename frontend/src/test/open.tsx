import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, useLocation } from "react-router";
import { vi } from "vitest";
import { App } from "../App";
import { answers } from "./replies";

export type Order = { path: string; body: unknown; key: string | undefined };
type Refusal = { refused: string; code: number };

/** An answer of the server that is not a yes. */
export const refusal = (refused: string, code = 400): Refusal => ({ refused, code });

function Address() {
  const { pathname, search } = useLocation();
  return <output data-testid="address">{pathname + search}</output>;
}
export const address = () => screen.getByTestId("address").textContent;

/** Opens the app at `path` on a made-up server. Gives the orders that it got, and its answers,
 * which a test can change while the page is open. */
export function open(path: string, other: Record<string, unknown> = {}) {
  const orders: Order[] = [];
  const says = { ...answers, ...other };
  vi.stubGlobal("fetch", async (url: string, init: RequestInit = {}) => {
    const asked = url.replace(/^\/api/, "").replace(/\?.*$/, "");
    if (init.method === "POST") {
      const key = (init.headers as Record<string, string>)["X-Mlteam-Key"];
      orders.push({ path: asked, body: JSON.parse(String(init.body)), key });
    }
    const said = says[asked] ?? refusal("There is no such thing.", 404);
    const no = typeof said === "object" && "refused" in said ? (said as Refusal) : null;
    return new Response(JSON.stringify(no ? { error: no.refused } : said), { status: no?.code ?? 200 });
  });
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const shown = render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <App />
        <Address />
      </MemoryRouter>
    </QueryClientProvider>,
  );
  const again = () => client.invalidateQueries();
  return { ...shown, orders, says, again, user: userEvent.setup() };
}
