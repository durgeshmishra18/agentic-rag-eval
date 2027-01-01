import '@testing-library/jest-dom/vitest';

// Stub scrollIntoView for jsdom
Element.prototype.scrollIntoView = () => {};

// Minimal ResizeObserver polyfill for Recharts in jsdom
class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
if (!globalThis.ResizeObserver) {
  globalThis.ResizeObserver = ResizeObserverStub as unknown as typeof ResizeObserver;
}
