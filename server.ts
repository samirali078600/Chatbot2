import express from "express";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI } from "@google/genai";

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(express.json({ limit: "10mb" }));

  // Universal API Chat Streaming Endpoint
  app.post("/api/chat", async (req, res) => {
    try {
      const {
        messages,
        model,
        provider,
        systemInstruction,
        temperature,
        apiKey,
        endpoint,
      } = req.body;

      const userKey = typeof apiKey === "string" ? apiKey.trim() : "";
      
      // Auto-detect provider if not explicitly set
      let effectiveProvider = provider || "auto";
      if (effectiveProvider === "auto") {
        if (userKey.startsWith("gsk_")) {
          effectiveProvider = "groq";
        } else if (userKey.startsWith("sk-or-")) {
          effectiveProvider = "openrouter";
        } else if (userKey.startsWith("AIzaSy")) {
          effectiveProvider = "gemini";
        } else if (userKey.startsWith("sk-")) {
          effectiveProvider = "openai";
        } else if (!userKey && process.env.GEMINI_API_KEY) {
          effectiveProvider = "gemini";
        } else if (userKey) {
          effectiveProvider = "custom";
        } else {
          effectiveProvider = "gemini";
        }
      }

      res.setHeader("Content-Type", "text/event-stream");
      res.setHeader("Cache-Control", "no-cache");
      res.setHeader("Connection", "keep-alive");

      // -------------------------------------------------------------
      // PROVIDER 1: GROQ API (Ultra-fast free LLMs)
      // -------------------------------------------------------------
      if (effectiveProvider === "groq" || userKey.startsWith("gsk_")) {
        const groqKey = userKey || process.env.GROQ_API_KEY;
        if (!groqKey) {
          return res.status(400).json({
            error: {
              message: "Missing Groq API Key. Get your free key starting with 'gsk_' at https://console.groq.com/keys",
            },
          });
        }

        let groqModel = model || "llama-3.3-70b-versatile";
        if (groqModel.toLowerCase().includes("gemini") || groqModel.toLowerCase().startsWith("gpt-") || groqModel.toLowerCase().startsWith("claude-")) {
          groqModel = "llama-3.3-70b-versatile";
        }
        const groqMessages = [];

        if (systemInstruction) {
          groqMessages.push({
            role: "system",
            content: systemInstruction,
          });
        }

        (messages || []).forEach((m: { role: string; text: string }) => {
          groqMessages.push({
            role: m.role === "user" ? "user" : "assistant",
            content: m.text || "",
          });
        });

        const groqRes = await fetch("https://api.groq.com/openai/v1/chat/completions", {
          method: "POST",
          headers: {
            "Authorization": `Bearer ${groqKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: groqModel,
            messages: groqMessages,
            stream: true,
            temperature: typeof temperature === "number" ? temperature : 0.7,
          }),
        });

        if (!groqRes.ok) {
          const errText = await groqRes.text();
          let errJson;
          try { errJson = JSON.parse(errText); } catch (_) {}
          const errMsg = errJson?.error?.message || errText || "Groq API error";
          return res.write(`data: ${JSON.stringify({ error: `Groq Error: ${errMsg}` })}\n\n`);
        }

        const reader = groqRes.body?.getReader();
        const decoder = new TextDecoder("utf-8");

        if (reader) {
          let buffer = "";
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
              const trimmed = line.trim();
              if (trimmed.startsWith("data: ")) {
                const dataStr = trimmed.substring(6);
                if (dataStr === "[DONE]") break;
                try {
                  const parsed = JSON.parse(dataStr);
                  const delta = parsed.choices?.[0]?.delta?.content || "";
                  if (delta) {
                    res.write(`data: ${JSON.stringify({ text: delta })}\n\n`);
                  }
                } catch (_) {}
              }
            }
          }
        }

        res.write("data: [DONE]\n\n");
        return res.end();
      }

      // -------------------------------------------------------------
      // PROVIDER 2: OPENROUTER / OPENAI / CUSTOM OPENAI-COMPATIBLE
      // -------------------------------------------------------------
      if (effectiveProvider === "openrouter" || effectiveProvider === "openai" || effectiveProvider === "custom") {
        const targetUrl =
          effectiveProvider === "openrouter"
            ? "https://openrouter.ai/api/v1/chat/completions"
            : (endpoint ? (endpoint.endsWith("/chat/completions") ? endpoint : `${endpoint.replace(/\/$/, "")}/chat/completions`) : "https://api.openai.com/v1/chat/completions");

        const customMessages = [];
        if (systemInstruction) {
          customMessages.push({ role: "system", content: systemInstruction });
        }
        (messages || []).forEach((m: { role: string; text: string }) => {
          customMessages.push({
            role: m.role === "user" ? "user" : "assistant",
            content: m.text || "",
          });
        });

        const customRes = await fetch(targetUrl, {
          method: "POST",
          headers: {
            "Authorization": `Bearer ${userKey}`,
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            model: model || (effectiveProvider === "openrouter" ? "meta-llama/llama-3.1-8b-instruct:free" : "gpt-4o-mini"),
            messages: customMessages,
            stream: true,
            temperature: typeof temperature === "number" ? temperature : 0.7,
          }),
        });

        if (!customRes.ok) {
          const errText = await customRes.text();
          let errJson;
          try { errJson = JSON.parse(errText); } catch (_) {}
          const errMsg = errJson?.error?.message || errText || "API error";
          return res.write(`data: ${JSON.stringify({ error: `Provider Error: ${errMsg}` })}\n\n`);
        }

        const reader = customRes.body?.getReader();
        const decoder = new TextDecoder("utf-8");

        if (reader) {
          let buffer = "";
          while (true) {
            const { done, value } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";

            for (const line of lines) {
              const trimmed = line.trim();
              if (trimmed.startsWith("data: ")) {
                const dataStr = trimmed.substring(6);
                if (dataStr === "[DONE]") break;
                try {
                  const parsed = JSON.parse(dataStr);
                  const delta = parsed.choices?.[0]?.delta?.content || "";
                  if (delta) {
                    res.write(`data: ${JSON.stringify({ text: delta })}\n\n`);
                  }
                } catch (_) {}
              }
            }
          }
        }

        res.write("data: [DONE]\n\n");
        return res.end();
      }

      // -------------------------------------------------------------
      // PROVIDER 3: GOOGLE GEMINI (Default / Native)
      // -------------------------------------------------------------
      let effectiveKey = process.env.GEMINI_API_KEY;
      if (userKey && userKey.startsWith("AIzaSy")) {
        effectiveKey = userKey;
      }

      if (!effectiveKey) {
        return res.status(400).json({
          error: {
            message:
              "No valid Gemini API key found. If using Groq, enter key starting with 'gsk_'. For Gemini, enter key starting with 'AIzaSy' from https://aistudio.google.com/app/apikey",
          },
        });
      }

      const ai = new GoogleGenAI({ apiKey: effectiveKey });

      const contents = (messages || []).map((m: { role: string; text: string }) => ({
        role: m.role === "user" ? "user" : "model",
        parts: [{ text: m.text || "" }],
      }));

      let geminiModel = model && !model.includes("/") ? model : "gemini-2.5-flash";
      if (geminiModel.toLowerCase().includes("llama") || geminiModel.toLowerCase().includes("mixtral") || geminiModel.toLowerCase().startsWith("gpt-")) {
        geminiModel = "gemini-2.5-flash";
      }

      const responseStream = await ai.models.generateContentStream({
        model: geminiModel,
        contents,
        config: {
          systemInstruction: systemInstruction || "You are Samir AI, a helpful, friendly, and intelligent AI assistant.",
          temperature: typeof temperature === "number" ? temperature : 0.7,
        },
      });

      for await (const chunk of responseStream) {
        if (chunk.text) {
          res.write(`data: ${JSON.stringify({ text: chunk.text })}\n\n`);
        }
      }

      res.write("data: [DONE]\n\n");
      res.end();
    } catch (error: any) {
      console.error("Server API Chat Error:", error);
      if (!res.headersSent) {
        res.status(500).json({
          error: {
            message: error.message || "Failed to generate AI response.",
          },
        });
      } else {
        res.write(`data: ${JSON.stringify({ error: error.message })}\n\n`);
        res.end();
      }
    }
  });

  // Health check
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", server: "Samir AI Backend", providers: ["gemini", "groq", "openrouter", "openai", "custom"] });
  });

  // Vite middleware for dev / static serving for prod
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
