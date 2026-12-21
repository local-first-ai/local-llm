// SPDX-License-Identifier: Apache-2.0
import { MarkdownBlock, markdownBlocks } from '../services/Markdown';

import { FormulaCache, InlinePart } from '../services/Formula';

@Component
export struct MarkdownReply {
  @Prop source: string;
  private formulas: FormulaCache = new FormulaCache();

  private headingSize(level: number): number {
    return level === 1 ? 21 : (level === 2 ? 18 : 16);
  }

  @Builder
  private richLine(body: string, size: number, strong: boolean, muted: boolean) {
    Text() {
      ForEach(this.formulas.parts(body), (part: InlinePart) => {
        if (part.equation) {
          ImageSpan(part.equation.pixels).width(part.equation.width).height(part.equation.height)
            .verticalAlign(ImageSpanAlignment.CENTER)
        } else {
          Span(part.run.text)
            .fontSize(part.run.code ? size - 1 : size)
            .fontWeight(strong || part.run.bold ? FontWeight.Bold : FontWeight.Normal)
            .fontFamily(part.run.code ? 'monospace' : 'HarmonyOS Sans')
            .fontStyle(part.run.italic ? FontStyle.Italic : FontStyle.Normal)
            .decoration({ type: part.run.strike ? TextDecorationType.LineThrough : TextDecorationType.None })
            .fontColor(part.run.code ? '#146F67' : (part.run.link ? '#4264DE' : (muted ? '#52617A' : '#1C2335')))
        }
      }, (_part: InlinePart, index: number) => index.toString())
    }
    .lineHeight(size + 8)
    .width('100%')
    .copyOption(CopyOptions.InApp)
  }

  @Builder
  private code(block: MarkdownBlock) {
    Column({ space: 4 }) {
      if (block.marker.length > 0) {
        Text(block.marker).fontSize(11).fontColor('#52617A').maxLines(1)
      }
      Scroll() {
        Text(block.body).fontFamily('monospace').fontSize(13).lineHeight(20)
          .fontColor('#174E56').copyOption(CopyOptions.InApp)
      }
      .scrollable(ScrollDirection.Horizontal)
      .align(Alignment.Start)
      .width('100%')
    }
    .alignItems(HorizontalAlign.Start)
    .padding(10).width('100%').borderRadius(8).backgroundColor('#F2F5FA')
  }

  @Builder
  private table(block: MarkdownBlock) {
    Scroll() {
      Column() {
        ForEach(block.rows, (row: string[], r: number) => {
          Row() {
            ForEach(row, (cell: string) => {
              Column() {
                this.richLine(cell, 13, r === 0, false)
              }
              .padding(8)
              .width(132)
            }, (_cell: string, c: number) => c.toString())
          }
          .alignItems(VerticalAlign.Top)
          .backgroundColor(r === 0 ? '#E6EDFA' : (r % 2 === 0 ? '#F3F6FB' : '#F9FAFD'))
        }, (_row: string[], r: number) => r.toString())
      }
    }
    .scrollable(ScrollDirection.Horizontal)
    .align(Alignment.Start)
    .width('100%').borderRadius(6)
  }

  build() {
    Column({ space: 7 }) {
      // Stable keys retain completed blocks during streaming. Only an edited
      // block (usually the last line) needs new inline spans.
      ForEach(markdownBlocks(this.source), (block: MarkdownBlock) => {
        if (block.kind === 'heading') {
          Column() {
            this.richLine(block.body, this.headingSize(block.marker.length), true, false)
          }.padding({ top: 5 })
        } else if (block.kind === 'rule') {
          Divider().color('#DFE5F0').margin({ top: 4, bottom: 4 })
        } else if (block.kind === 'item') {
          Row({ space: 6 }) {
            Text(block.marker).fontSize(15).lineHeight(23).fontColor('#4264DE')
            Column() {
              this.richLine(block.body, 16, false, false)
            }.layoutWeight(1)
          }.alignItems(VerticalAlign.Top).padding({ left: block.indent * 7 }).width('100%')
        } else if (block.kind === 'quote') {
          Column() {
            this.richLine(block.body, 16, false, true)
          }.border({ width: { left: 3 }, color: '#829AEE' }).padding({ left: 10 }).width('100%')
        } else if (block.kind === 'math') {
          ForEach(this.formulas.parts(block.body), (part: InlinePart) => {
            if (part.equation) {
              Scroll() {
                Image(part.equation.pixels).width(part.equation.width).height(part.equation.height)
                  .objectFit(ImageFit.Contain).accessibilityText(part.run.formula)
              }.scrollable(ScrollDirection.Horizontal).align(Alignment.Center)
              .width('100%').padding({ top: 8, bottom: 8 })
            } else {
              Text(part.run.text).fontColor('#1C2335').fontSize(15).copyOption(CopyOptions.InApp)
            }
          }, (_part: InlinePart, index: number) => index.toString())
        } else if (block.kind === 'code') {
          this.code(block)
        } else if (block.kind === 'table') {
          this.table(block)
        } else {
          this.richLine(block.body, 16, false, false)
        }
      }, (block: MarkdownBlock, index: number) => block.key(index))
    }
    .alignItems(HorizontalAlign.Start)
    .width('100%')
  }
}
