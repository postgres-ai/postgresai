import type { ParsedExplain } from '../types';
export declare function formatBreakableLabel(text: string): Array<Node | string>;
export declare function renderBreakdownPanel(parsed: ParsedExplain, onJumpNode: (id: string) => void): HTMLElement;
