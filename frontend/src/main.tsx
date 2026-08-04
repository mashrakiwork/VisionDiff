import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { focusManager, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import App from "./App";
import "./index.css";

/**
 * Stop polling when nobody is looking.
 *
 * Several screens poll on a timer — hardware every 4s, readiness every 8s, runner
 * state every 3s — and every one of those reaches LM Studio. React Query already
 * pauses timers when the *tab* is hidden, but a browser window sitting behind
 * another application is still `visibilityState === "visible"`, so the polling
 * carried on against a machine whose owner had walked away from it. Each cycle
 * shows up as a `GET /api/v1/models` in the LM Studio log, which is noise in the
 * one log you actually need while debugging a run.
 *
 * Teaching the focus manager about window blur makes every interval-driven query
 * stop at once, because React Query gates its timers on `focusManager.isFocused()`
 * unless a query opts out with `refetchIntervalInBackground`. Nothing goes stale
 * as a result: `refetchOnWindowFocus` brings everything current the moment the
 * window comes back.
 *
 * SSE is deliberately untouched. A run in progress must keep streaming into the
 * console whether or not the window has focus — that is the whole point of
 * leaving it running while you do something else.
 */
focusManager.setEventListener((handleFocus) => {
  const update = () => handleFocus(document.visibilityState === "visible" && document.hasFocus());

  window.addEventListener("visibilitychange", update, false);
  window.addEventListener("focus", update, false);
  window.addEventListener("blur", update, false);

  return () => {
    window.removeEventListener("visibilitychange", update);
    window.removeEventListener("focus", update);
    window.removeEventListener("blur", update);
  };
});

const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      // Hardware and Model state change underneath us as models load and unload,
      // so nothing here is cached for long.
      staleTime: 2_000,
      retry: 1,
      refetchOnWindowFocus: true,
    },
  },
});

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <App />
    </QueryClientProvider>
  </StrictMode>,
);
