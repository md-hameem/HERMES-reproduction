// Render the editable Word companions from their UTF-8 text sources.
const fs = require("node:fs");
const path = require("node:path");
const { Document, Packer, Paragraph, TextRun } = require("docx");

const bundle = path.join(__dirname, "..", "submission_package");
const read = (name) => fs.readFileSync(path.join(bundle, name), "utf8").trim();

function paragraph(text, options = {}) {
    return new Paragraph({
        children: [new TextRun({ text, bold: options.bold ?? false })],
        ...(options.bullet ? { bullet: { level: 0 } } : {}),
        keepLines: true,
        keepNext: options.bold ?? false,
    });
}

async function save(name, paragraphs) {
    const doc = new Document({
        styles: {
            default: {
                document: {
                    run: { font: "Arial", size: 22 },
                    paragraph: { spacing: { after: 115, line: 260 } },
                },
            },
        },
        sections: [{
            properties: {
                page: {
                    size: { width: 11906, height: 16838 },
                    margin: { top: 1296, right: 1440, bottom: 1296, left: 1440 },
                },
            },
            children: paragraphs,
        }],
    });
    fs.writeFileSync(path.join(bundle, name), await Packer.toBuffer(doc));
}

async function main() {
    const highlights = read("highlights.txt").split(/\r?\n/).map((line) =>
        paragraph(line.slice(2), { bullet: true }));

    const letter = read("cover_letter.md").split(/\r?\n/).filter((line) => line.trim())
        .map((line) => {
            const title = line.startsWith("# ");
            const bullet = line.startsWith("- ");
            const text = line.replace(/^(?:# |- )/, "").replaceAll("**", "");
            return paragraph(text, { bold: title, bullet });
        });

    const vitae = read("vitae.txt").split(/\r?\n\r?\n/).flatMap((block) =>
        block.split(/\r?\n/).map((line, index) => paragraph(line, { bold: index === 0 })));

    await save("highlights.docx", highlights);
    await save("cover_letter.docx", letter);
    await save("vitae.docx", vitae);
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
