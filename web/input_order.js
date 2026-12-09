import { app } from "../../scripts/app.js";

function migratePorts(graph) {
    const reordered = new Set();
    for (const node of graph.nodes ?? []) {
        if (node.type !== "PixelDriftFix") continue;
        if (node.outputs?.length === 1 && node.outputs[0].type === "IMAGE") {
            node.outputs[0].name = "fixed_image";
            delete node.outputs[0].localized_name;
            node.outputs.push(
                { name: "mask", type: "MASK", links: null },
                { name: "fixed_rgb", type: "IMAGE", links: null },
            );
        }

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
        migratePorts(subgraph);
    }
}

app.registerExtension({
    name: "PixelDriftFix.InputOrder",
    beforeConfigureGraph(graphData) {
        migratePorts(graphData);
    },
});
