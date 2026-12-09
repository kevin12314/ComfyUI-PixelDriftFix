import { app } from "../../scripts/app.js";

function migrateInputOrder(graph) {
    const reordered = new Set();
    for (const node of graph.nodes ?? []) {
        if (node.type !== "PixelDriftFix") continue;
        const [source, edited] = node.inputs ?? [];
        if (source?.name !== "source_image" || edited?.name !== "edited_image") continue;

        // Bypass uses slot 0. Move the ports and their link endpoints together.
        [node.inputs[0], node.inputs[1]] = [edited, source];
        reordered.add(node.id);
    }

    for (const link of [...(graph.links ?? []), ...(graph.floatingLinks ?? [])]) {
        if (Array.isArray(link)) {
            if (reordered.has(link[3]) && (link[4] === 0 || link[4] === 1)) {
                link[4] = 1 - link[4];
            }
        } else if (reordered.has(link.target_id) && (link.target_slot === 0 || link.target_slot === 1)) {
            link.target_slot = 1 - link.target_slot;
        }
    }

    for (const subgraph of graph.definitions?.subgraphs ?? []) {
        migrateInputOrder(subgraph);
    }
}

app.registerExtension({
    name: "PixelDriftFix.InputOrder",
    beforeConfigureGraph(graphData) {
        migrateInputOrder(graphData);
    },
});
