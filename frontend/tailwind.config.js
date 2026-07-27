/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,jsx}"],
  theme: {
    extend: {
      colors: {
        slate: {
          950: "#0A0E17",
          900: "#0F1522",
          800: "#161E2E",
          700: "#212B40",
        },
        signal: {
          500: "#3B82F6",
          400: "#60A5FA",
        },
        alert: {
          500: "#EF4444",
          400: "#F87171",
        },
        safe: {
          500: "#22C55E",
          400: "#4ADE80",
        },
      },
      fontFamily: {
        display: ["'Space Grotesk'", "sans-serif"],
        body: ["'Inter'", "sans-serif"],
        mono: ["'JetBrains Mono'", "monospace"],
      },
    },
  },
  plugins: [],
};
