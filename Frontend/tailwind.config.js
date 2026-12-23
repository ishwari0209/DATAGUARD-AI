/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          'Inter',
          '-apple-system',
          'BlinkMacSystemFont',
          'Segoe UI',
          'Roboto',
          'sans-serif',
        ],
        mono: ['JetBrains Mono', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      colors: {
        canvas: '#EAF6FF',
        surface: '#FFFFFF',
        navy: {
          DEFAULT: '#101828',
          hover: '#1D2939',
        },
        ink: {
          DEFAULT: '#101828',
          muted: '#475467',
          subtle: '#667085',
        },
        brand: {
          50: '#EAF6FF',
          100: '#D6EEFF',
          200: '#B5E0FE',
          300: '#7DD3FC',
          400: '#38BDF8',
          500: '#0EA5E9',
          600: '#0284C7',
          700: '#0369A1',
        },
      },
      boxShadow: {
        card: '0 1px 2px rgba(16, 24, 40, 0.04), 0 6px 20px rgba(56, 189, 248, 0.08)',
        elevated: '0 12px 36px -6px rgba(16, 24, 40, 0.08), 0 4px 18px rgba(56, 189, 248, 0.14)',
        'sky-glow': '0 10px 35px -5px rgba(56, 189, 248, 0.25)',
      },
    },
  },
  plugins: [],
};
