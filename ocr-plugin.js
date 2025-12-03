"use strict";

const fs = require("fs");
const path = require("path");
const os = require("os");
const { exec } = require("child_process");
const crypto = require('crypto');
const { DocumentProcessorServiceClient } = require("@google-cloud/documentai");

// ------------------ Configuration ------------------
const KEYFILE =
    process.env.GOOGLE_APPLICATION_CREDENTIALS ||
    "/home/deep/Vivek/ocrproject/credentials/thaiocr-479508-4f3919a4b47b.json";
const PROCESSOR =
    process.env.DOC_AI_PROCESSOR ||
    "projects/692115240022/locations/us/processors/b0694b98d629bc61";

// Rendering + preprocessing (SAME AS ORIGINAL)
const DPI = Number(process.env.DPI || 450);
const TARGET_WIDTH = Number(process.env.TARGET_WIDTH || 3200);
const DESKEW = process.env.DESKEW || "40%";
const CONTRAST_STRETCH = process.env.CONTRAST_STRETCH || "0.5%x0.5%";
const UNGAMMA = process.env.UNGAMMA || "1.0";
const SHARP = process.env.SHARP || "0x1.0";
const MEDIAN = Number(process.env.MEDIAN || 1);
const ADAPTIVE_WINDOW = process.env.ADAPTIVE_WINDOW || "35x35";
const ADAPTIVE_BIAS = process.env.ADAPTIVE_BIAS || "10%";
const DESPECKLE = Number(process.env.DESPECKLE || 1);
const MORPH_CLOSE = Number(process.env.MORPH_CLOSE || 1);

const MAX_FILE_SIZE_MB = 20;
const MAX_RETRIES = 3;
const RETRY_DELAY_MS = 2000;
// ---------------------------------------------------

// Initialize Document AI client
let docAiClient;
try {
    if (!fs.existsSync(KEYFILE)) {
        throw new Error(`Credentials file not found: ${KEYFILE}`);
    }
    docAiClient = new DocumentProcessorServiceClient({ keyFilename: KEYFILE });
} catch (err) {
    console.error(`Failed to initialize Document AI client: ${err.message}`);
    process.exit(1);
}

const execp = (cmd, description = "Command") =>
    new Promise((resolve, reject) => {
        exec(cmd, { maxBuffer: 1024 * 1024 * 400 }, (err, stdout, stderr) => {
            if (err) {
                const errorDetails = [
                    `${description} failed`,
                    stderr ? `Error: ${stderr.trim()}` : err.message,
                    err.code ? `Exit code: ${err.code}` : null
                ].filter(Boolean).join(' | ');
                return reject(new Error(errorDetails));
            }
            resolve((stdout || "").trim());
        });
    });

function ensureDir(dir) {
    try {
        if (!fs.existsSync(dir)) {
            fs.mkdirSync(dir, { recursive: true });
        }
        fs.accessSync(dir, fs.constants.W_OK);
    } catch (err) {
        if (err.code === 'EACCES') {
            throw new Error(`Permission denied: Cannot create/write to directory: ${dir}\nTry: sudo chmod 755 ${dir}`);
        } else if (err.code === 'ENOSPC') {
            throw new Error(`Disk full: Cannot create directory: ${dir}\nFree up some disk space.`);
        } else {
            throw new Error(`Failed to create directory ${dir}: ${err.message}`);
        }
    }
}

function numericPageSort(a, b) {
    try {
        const matchA = a.match(/(\d+)(?=\D*$)/);
        const matchB = b.match(/(\d+)(?=\D*$)/);
        const na = matchA ? Number(matchA[1]) : 0;
        const nb = matchB ? Number(matchB[1]) : 0;
        return na - nb;
    } catch (err) {
        console.log(`File sorting failed: ${err.message}`);
        return 0;
    }
}

function normalizeText(text) {
    return (text || "")
        .replace(/\r\n/g, "\n")
        .replace(/[ \t]+\n/g, "\n")
        .replace(/\n{3,}/g, "\n\n")
        .trim();
}

async function convertPdfToPng(pdfPath, outDir, dpi) {
    try {
        console.log(`Converting PDF to PNG @ ${dpi} DPI...`);

        ensureDir(outDir);
        const prefix = path.join(outDir, "page");

        try {
            await execp(
                `pdftoppm -png -r ${dpi} "${pdfPath}" "${prefix}"`,
                'PDF to PNG conversion'
            );
        } catch (err) {
            const errorMsg = err.message.toLowerCase();

            if (errorMsg.includes('syntax error') || errorMsg.includes('damaged')) {
                throw new Error(`PDF file is corrupted or invalid: ${pdfPath}`);
            } else if (errorMsg.includes('encrypted') || errorMsg.includes('password')) {
                throw new Error(`PDF is password protected: ${pdfPath}`);
            } else if (errorMsg.includes('permission denied')) {
                throw new Error(`Cannot read PDF file: ${pdfPath}`);
            } else if (errorMsg.includes('no space left') || errorMsg.includes('enospc')) {
                throw new Error(`Disk full! Cannot create PNG files in: ${outDir}`);
            } else if (errorMsg.includes('command not found')) {
                throw new Error(`pdftoppm not installed. Install: sudo apt-get install poppler-utils`);
            } else {
                throw new Error(`PDF conversion failed: ${err.message}`);
            }
        }

        let pages;
        try {
            pages = fs
                .readdirSync(outDir)
                .filter((f) => f.startsWith("page") && f.endsWith(".png"))
                .sort(numericPageSort)
                .map((f) => path.join(outDir, f));
        } catch (err) {
            throw new Error(`Cannot read output directory ${outDir}: ${err.message}`);
        }

        if (!pages.length) {
            throw new Error(`No PNG files generated. PDF may be encrypted, empty, or corrupted: ${pdfPath}`);
        }

        let totalSize = 0;
        for (const page of pages) {
            try {
                const stats = fs.statSync(page);
                totalSize += stats.size;

                if (stats.size < 1000) {
                    console.log(`Warning: ${path.basename(page)} is very small (${stats.size} bytes)`);
                }
            } catch (err) {
                console.log(`Cannot stat file ${path.basename(page)}: ${err.message}`);
            }
        }

        console.log(`Generated ${pages.length} page(s) | Total: ${(totalSize / 1024 / 1024).toFixed(2)} MB`);

        return pages;

    } catch (err) {
        throw new Error(`convertPdfToPng failed: ${err.message}`);
    }
}

async function imagemagickOcrEnhance(inputPath, outputPath) {
    try {
        if (!fs.existsSync(inputPath)) {
            throw new Error(`Input image not found: ${inputPath}`);
        }

        const inputStats = fs.statSync(inputPath);
        if (inputStats.size === 0) {
            throw new Error(`Input image is empty: ${inputPath}`);
        }

        const engines = ["convert", "magick"];

        const common = [
            `"${inputPath}"`,
            "-alpha", "off",
            "-colorspace", "Gray",
            "-filter", "Lanczos",
            "-resize", `${TARGET_WIDTH}x`,
            "-deskew", DESKEW,
            "-contrast-stretch", CONTRAST_STRETCH,
            "-gamma", UNGAMMA,
            "-median", String(MEDIAN),
            "-unsharp", SHARP,
        ];

        if (DESPECKLE) common.push("-despeckle");
        if (MORPH_CLOSE) common.push("-morphology", "Close", "Diamond:1");

        const strategies = [
            ["-adaptive-threshold", `${ADAPTIVE_WINDOW}+${ADAPTIVE_BIAS}`],
            ["-lat", `${ADAPTIVE_WINDOW}-${ADAPTIVE_BIAS}`],
            ["-blur", "0x1", "-threshold", "55%"],
        ];

        let lastErr = null;

        for (const engine of engines) {
            for (const strat of strategies) {
                const cmd = `${engine} ${[...common, ...strat, `"${outputPath}"`].join(" ")}`;
                try {
                    await execp(cmd, `ImageMagick (${engine})`);

                    if (!fs.existsSync(outputPath)) {
                        throw new Error(`Output file not created: ${outputPath}`);
                    }

                    const outputStats = fs.statSync(outputPath);
                    if (outputStats.size === 0) {
                        throw new Error(`Output file is empty: ${outputPath}`);
                    }

                    return; // Success

                } catch (e) {
                    lastErr = e;
                    const errorMsg = e.message.toLowerCase();

                    if (errorMsg.includes('command not found')) {
                        throw new Error(`ImageMagick not installed. Install: sudo apt-get install imagemagick`);
                    }

                    if (errorMsg.includes('memory') || errorMsg.includes('resource limit')) {
                        throw new Error(`ImageMagick memory limit exceeded. Image too large (${(inputStats.size / 1024 / 1024).toFixed(2)} MB)`);
                    }
                }
            }
        }

        throw new Error(`All ImageMagick strategies failed: ${lastErr?.message || 'Unknown error'}`);

    } catch (err) {
        throw new Error(`imagemagickOcrEnhance failed: ${err.message}`);
    }
}

async function docAiOcrImage(imagePath, retryCount = 0) {
    try {
        if (!fs.existsSync(imagePath)) {
            throw new Error(`Image not found: ${imagePath}`);
        }

        const stats = fs.statSync(imagePath);
        const fileSizeMB = stats.size / 1024 / 1024;

        if (fileSizeMB > MAX_FILE_SIZE_MB) {
            throw new Error(`Image too large (${fileSizeMB.toFixed(2)} MB). Max: ${MAX_FILE_SIZE_MB} MB`);
        }

        const bytes = fs.readFileSync(imagePath);
        const request = {
            name: PROCESSOR,
            rawDocument: {
                content: bytes.toString("base64"),
                mimeType: "image/png",
            },
        };

        const [result] = await docAiClient.processDocument(request);

        if (!result || !result.document) {
            throw new Error("Document AI returned empty response");
        }

        return result.document;

    } catch (apiErr) {
        const errorMsg = apiErr.message || '';
        const errorCode = apiErr.code || '';

        if (errorCode === 7 || errorMsg.includes('authentication')) {
            throw new Error(`Authentication failed. Check credentials file: ${KEYFILE}`);
        }

        if (errorCode === 8 || errorCode === 429 || errorMsg.includes('quota') || errorMsg.includes('rate limit')) {
            if (retryCount < MAX_RETRIES) {
                const waitTime = RETRY_DELAY_MS * Math.pow(2, retryCount);
                console.log(`Rate limited. Retrying in ${waitTime / 1000}s... (${retryCount + 1}/${MAX_RETRIES})`);
                await new Promise(resolve => setTimeout(resolve, waitTime));
                return docAiOcrImage(imagePath, retryCount + 1);
            }
            throw new Error(`Rate limit exceeded after ${MAX_RETRIES} retries`);
        }

        if (errorMsg.includes('ECONNREFUSED') || errorMsg.includes('ETIMEDOUT') || errorMsg.includes('network')) {
            if (retryCount < MAX_RETRIES) {
                console.log(`Network error. Retrying... (${retryCount + 1}/${MAX_RETRIES})`);
                await new Promise(resolve => setTimeout(resolve, RETRY_DELAY_MS));
                return docAiOcrImage(imagePath, retryCount + 1);
            }
            throw new Error(`Network error after ${MAX_RETRIES} retries`);
        }

        if (errorCode === 5 || errorMsg.includes('not found')) {
            throw new Error(`Invalid processor ID: ${PROCESSOR}`);
        }

        throw new Error(`Document AI failed: ${errorMsg}`);
    }
}

function cleanupTempDir(dir) {
    try {
        if (fs.existsSync(dir)) {
            fs.rmSync(dir, { recursive: true, force: true });
        }
    } catch (err) {
        console.log(`Warning: Could not cleanup temp directory: ${err.message}`);
    }
}

async function processOCRFromBase64(pdfBase64String) {
    console.log("Starting Thai OCR Pipeline (Base64 mode with full preprocessing)...\n");
    
    const SESSION_ID = crypto.randomBytes(8).toString('hex');
    const TEMP_DIR = path.join(os.tmpdir(), `ocr-${SESSION_ID}`);
    const TEMP_PDF = path.join(TEMP_DIR, "input.pdf");
    const PAGES_DIR = path.join(TEMP_DIR, "pages");
    const OCR_DIR = path.join(TEMP_DIR, "ocr_best");
    
    try {
        // === INPUT VALIDATION ===
        console.log("Validating inputs...");
        
        if (!pdfBase64String || typeof pdfBase64String !== 'string') {
            throw new Error('Invalid input: base64 string is required');
        }

        if (pdfBase64String.trim().length === 0) {
            throw new Error('Invalid input: base64 string is empty');
        }

        let cleanBase64 = pdfBase64String.trim();
        if (cleanBase64.includes('base64,')) {
            cleanBase64 = cleanBase64.split('base64,')[1];
        }

        const base64Regex = /^[A-Za-z0-9+/]+={0,2}$/;
        if (!base64Regex.test(cleanBase64)) {
            throw new Error('Invalid base64 format. Contains invalid characters');
        }

        if (cleanBase64.length < 100) {
            throw new Error('Invalid PDF: base64 string too short (possibly corrupted)');
        }

        // Decode and validate PDF
        let pdfBuffer;
        try {
            pdfBuffer = Buffer.from(cleanBase64, 'base64');
            const pdfHeader = pdfBuffer.toString('ascii', 0, 5);
            if (!pdfHeader.startsWith('%PDF')) {
                throw new Error('Invalid PDF: file signature not found. May be corrupted or not a PDF');
            }
        } catch (err) {
            if (err.message.includes('Invalid PDF')) throw err;
            throw new Error(`Failed to decode base64: ${err.message}`);
        }

        const fileSizeMB = pdfBuffer.length / (1024 * 1024);
        if (fileSizeMB > MAX_FILE_SIZE_MB) {
            throw new Error(`PDF too large (${fileSizeMB.toFixed(2)} MB). Max: ${MAX_FILE_SIZE_MB} MB`);
        }

        console.log(`PDF size: ${(pdfBuffer.length / 1024).toFixed(2)} KB`);

        // Validate credentials
        if (!fs.existsSync(KEYFILE)) {
            throw new Error(`Credentials file not found: ${KEYFILE}`);
        }

        try {
            fs.accessSync(KEYFILE, fs.constants.R_OK);
            const credData = JSON.parse(fs.readFileSync(KEYFILE, 'utf8'));
            if (!credData.type || !credData.project_id) {
                throw new Error(`Invalid credentials file format: ${KEYFILE}`);
            }
            console.log("Credentials valid");
        } catch (err) {
            if (err.message.includes('Invalid credentials')) throw err;
            throw new Error(`Cannot read credentials file: ${err.message}`);
        }
        
        if (!PROCESSOR || !PROCESSOR.includes("/processors/")) {
            throw new Error(`Invalid PROCESSOR ID: ${PROCESSOR}`);
        }
        console.log("Processor ID valid");
        console.log("Input validation passed\n");

        // === CREATE TEMP DIRECTORIES ===
        ensureDir(TEMP_DIR);
        ensureDir(PAGES_DIR);
        ensureDir(OCR_DIR);

        // === WRITE PDF TO TEMP FILE ===
        fs.writeFileSync(TEMP_PDF, pdfBuffer);
        console.log("Temporary PDF created\n");

        // === STEP 1: CONVERT PDF TO PNG ===
        const pagePngs = await convertPdfToPng(TEMP_PDF, PAGES_DIR, DPI);

        // === STEP 2: ENHANCE IMAGES ===
        console.log("\nEnhancing images for OCR...");
        const ocrImages = [];
        for (let i = 0; i < pagePngs.length; i++) {
            const img = pagePngs[i];
            const base = path.basename(img).replace(/\.png$/i, "");
            const out = path.join(OCR_DIR, `${base}-ocr-best.png`);
            
            console.log(`  [${i + 1}/${pagePngs.length}] ${path.basename(img)}`);
            
            try {
                await imagemagickOcrEnhance(img, out);
                ocrImages.push(out);
            } catch (err) {
                throw new Error(`Image enhancement failed for page ${i + 1}: ${err.message}`);
            }
        }
        console.log("All images enhanced\n");

        // === STEP 3: OCR PROCESSING ===
        console.log("Running Document AI OCR...");
        const perPageText = [];
        let fullTextDump = "";

        for (let i = 0; i < ocrImages.length; i++) {
            console.log(`  [${i + 1}/${ocrImages.length}] Processing ${path.basename(ocrImages[i])}`);
            
            try {
                const doc = await docAiOcrImage(ocrImages[i]);
                const txt = normalizeText(doc?.text || "");
                perPageText.push(txt);
                fullTextDump += `\n\n===== PAGE ${i + 1} =====\n\n${txt}\n`;
            } catch (err) {
                throw new Error(`OCR failed for page ${i + 1}: ${err.message}`);
            }
        }
        console.log("OCR completed\n");

        // === OUTPUT ===
        console.log("=".repeat(80));
        console.log("EXTRACTED TEXT:");
        console.log("=".repeat(80));
        console.log(fullTextDump.trim());
        console.log("=".repeat(80));
        console.log(`\nTotal pages: ${perPageText.length}`);
        console.log(`Text length: ${fullTextDump.trim().length} characters\n`);
        
        // Cleanup
        cleanupTempDir(TEMP_DIR);
        console.log("Temporary files cleaned up\n");

        return {
            success: true,
            text: fullTextDump.trim(),
            pages: perPageText.length,
            length: fullTextDump.trim().length
        };

    } catch (err) {
        console.error("\nERROR:", err.message);
        cleanupTempDir(TEMP_DIR);
        throw err;
    }
}

async function processFromFile(filePath) {
    console.log("Starting Thai OCR Pipeline (File mode with full preprocessing)...\n");
    
    try {
        console.log("Validating file...");
        
        if (!fs.existsSync(filePath)) {
            throw new Error(`File not found: ${filePath}`);
        }

        try {
            fs.accessSync(filePath, fs.constants.R_OK);
        } catch (err) {
            throw new Error(`Cannot read file: ${filePath}. Permission denied`);
        }

        const stats = fs.statSync(filePath);
        if (stats.size === 0) {
            throw new Error(`File is empty (0 bytes): ${filePath}`);
        }

        const fileSizeMB = stats.size / (1024 * 1024);
        if (fileSizeMB > MAX_FILE_SIZE_MB) {
            throw new Error(`File too large (${fileSizeMB.toFixed(2)} MB). Max: ${MAX_FILE_SIZE_MB} MB`);
        }

        console.log(`File size: ${(stats.size / 1024).toFixed(2)} KB`);

        const ext = path.extname(filePath).toLowerCase();
        if (ext !== '.pdf') {
            console.log(`Warning: File extension is '${ext}', expected '.pdf'`);
        }

        let pdfBuffer;
        try {
            pdfBuffer = fs.readFileSync(filePath);
        } catch (err) {
            throw new Error(`Failed to read file: ${err.message}`);
        }

        const pdfHeader = pdfBuffer.toString('ascii', 0, 5);
        if (!pdfHeader.startsWith('%PDF')) {
            throw new Error(`Invalid PDF file: signature not found. File may be corrupted or not a PDF`);
        }

        console.log("File validation passed\n");

        const base64String = pdfBuffer.toString('base64');
        return await processOCRFromBase64(base64String);
        
    } catch (err) {
        console.error("\nERROR:", err.message);
        throw err;
    }
}

// CLI mode
if (require.main === module) {
    const input = process.argv[2];
    
    if (!input) {
        console.error("Usage:");
        console.error("  With file: node ocr-base64-full.js /path/to/file.pdf");
        console.error("  With base64: node ocr-base64-full.js <base64-string>");
        process.exit(1);
    }
    
    if (fs.existsSync(input)) {
        processFromFile(input)
            .then(() => process.exit(0))
            .catch(() => process.exit(1));
    } else {
        processOCRFromBase64(input)
            .then(() => process.exit(0))
            .catch(() => process.exit(1));
    }
}

// For plugin usage
module.exports = { 
    processBase64: processOCRFromBase64,
    processFile: processFromFile
};
