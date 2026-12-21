// SPDX-License-Identifier: Apache-2.0
export interface TypesetResult {
  svg: string;
  width: number;
  height: number;
}

export function typeset(tex: string, display: boolean): TypesetResult | null;
