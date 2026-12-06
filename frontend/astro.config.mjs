import { defineConfig } from 'astro/config';

export default defineConfig({
  output: 'static',
  server: { host: 'localhost', port: 4321 },
});
