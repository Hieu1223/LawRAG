//go to https://luatvietnam.vn/thuat-ngu-phap-ly.html?page=1 then paste into console
(async () => {
    const BASE_URL = "https://luatvietnam.vn/thuat-ngu-phap-ly.html";
    const START_PAGE = 1;
    const END_PAGE = 289;
    const SELECTOR = ".td-tn2";
    const DELAY_MS = 300;

    const results = [];
    const seen = new Set();

    const sleep = ms =>
        new Promise(resolve => setTimeout(resolve, ms));

    for (let page = START_PAGE; page <= END_PAGE; page++) {
        try {
            const url = `${BASE_URL}?page=${page}`;

            let response;
            for (let attempt = 1; attempt <= 3; attempt++) {
                try {
                    response = await fetch(url, {
                        credentials: "same-origin"
                    });

                    if (!response.ok) {
                        throw new Error(`HTTP ${response.status}`);
                    }
                    break;
                } catch (error) {
                    if (attempt === 3) throw error;
                    await sleep(1000 * attempt);
                }
            }

            const html = await response.text();
            const doc = new DOMParser().parseFromString(
                html,
                "text/html"
            );

            const elements = doc.querySelectorAll(SELECTOR);

            if (elements.length === 0) {
                console.warn(`Page ${page}: No elements found`);
                continue;
            }

            let count = 0;

            for (const element of elements) {
                const value = element.textContent
                    .replace(/\s+/g, " ")
                    .trim();

                if (value && !seen.has(value)) {
                    seen.add(value);
                    results.push(value);
                    count++;
                }
            }

            console.log(
                `Page ${page}/${END_PAGE}: ${count} terms | Total: ${results.length}`
            );

        } catch (error) {
            console.error(`Page ${page} failed:`, error);
        }

        await sleep(DELAY_MS);
    }

    // Download results
    const blob = new Blob(
        [results.join("\n")],
        { type: "text/plain;charset=utf-8" }
    );

    const downloadUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");

    a.href = downloadUrl;
    a.download = "luatvietnam_terms.txt";
    a.click();

    URL.revokeObjectURL(downloadUrl);

    console.log("Finished!");
    console.log("Total unique terms:", results.length);
})();
