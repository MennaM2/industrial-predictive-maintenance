import { defineConfig, loadEnv } from "vite";
import { tanstackStart } from "@tanstack/react-start/plugin/vite";
import viteReact from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import tsConfigPaths from "vite-tsconfig-paths";
import { nitro } from "nitro/vite";

export default defineConfig(({ mode }) => {
  // Server functions read SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY from process.env,
  // so load every variable from .env (not only the VITE_-prefixed ones).
  Object.assign(process.env, loadEnv(mode, process.cwd(), ""));

  return {
    plugins: [
      tsConfigPaths(),
      // Redirect the bundled server entry to src/server.ts (our SSR error wrapper).
      tanstackStart({ server: { entry: "server" } }),
      nitro(),
      viteReact(),
      tailwindcss(),
    ],
    resolve: { dedupe: ["react", "react-dom"] },
  };
});
