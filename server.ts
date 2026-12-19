import express from 'express';
import dotenv from 'dotenv';
import path from 'path';
import fs from 'fs';
import dns from 'dns/promises';
import net from 'net';
import {
  ALLOWED_MIME_TYPES,
  GenerationSettingsPayload,
  STYLE_GUIDANCE,
  TARGET_MODEL_GUIDANCE,
  WORKSPACE_TAB_GUIDANCE,
  analyzeImageAndGeneratePrompt,
  analyzeImageAndGeneratePromptStream,
  applyAdvancedEditorChanges,
  chatWithPromptAssistant,
  enhanceOrScorePrompt,
  generateNegativePrompt,
  generatePromptFromTextStream,
  mapGeminiError,
  regeneratePromptForStyle,
} from './server/geminiService.js';
import {
  ALLOWED_CREATION_ASPECT_RATIOS,
  ALLOWED_IMAGE_RESOLUTIONS,
  ALLOWED_VIDEO_ASPECT_RATIOS,
  ALLOWED_VIDEO_DURATIONS,
  ALLOWED_VIDEO_MODES,
  CREATION_IMAGE_MODELS,
  CREATION_STYLES,
  CREATION_VIDEO_MODELS,
  cancelActiveImageGeneration,
  cancelCreationVideoJob,
  clearAllTempCreationState,
  generateCreationImage,
  getTempMedia,
  mapCreationError,
  pollCreationVideoJob,
  startCreationVideoJob,
} from './server/creationService.js';

dotenv.config();

const app = express();
const PORT = Number(process.env.PORT) || 3000;
const MAX_BASE64_CHARS = 8 * 1024 * 1024;
const SERVER_TIMEOUT_MS = 35_000;

app.use(express.json({ limit: '10mb' }));

const ALLOWED_ASPECT_RATIOS = new Set(['auto', '16:9', '4:3', '1:1', '9:16', '2:3']);

function sanitizeSettings(raw: unknown): GenerationSettingsPayload {
  const s = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const workspaceTab =
    typeof s.workspaceTab === 'string' && s.workspaceTab in WORKSPACE_TAB_GUIDANCE
      ? s.workspaceTab
      : 'image-prompts';
  const targetModel =
    typeof s.targetModel === 'string' && s.targetModel in TARGET_MODEL_GUIDANCE
      ? s.targetModel
      : workspaceTab === 'video-prompts'
        ? 'sora-veo'
        : 'general';
  const aspectRatio =
    typeof s.aspectRatio === 'string' && ALLOWED_ASPECT_RATIOS.has(s.aspectRatio)
      ? s.aspectRatio
      : 'auto';

  return {
    workspaceTab,
    targetModel,
    aspectRatio,
    includeNegative: s.includeNegative !== false,
    includeCameraSpecs: s.includeCameraSpecs !== false,
  };
}

function isPrivateOrBlockedIp(ip: string): boolean {
  const normalized = ip.toLowerCase();
  if (net.isIPv4(normalized)) {
    const parts = normalized.split('.').map(Number);
    if (parts.length !== 4 || parts.some((n) => Number.isNaN(n))) return true;
    const [a, b] = parts;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true; // Link-local / Cloud metadata
    if (a === 172 && b >= 16 && b <= 31) return true; // RFC1918
    if (a === 192 && b === 168) return true; // RFC1918
    if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
    if (a >= 224) return true; // Multicast / reserved
    return false;
  }
  if (net.isIPv6(normalized)) {
    if (normalized === '::' || normalized === '::1') return true;
    if (normalized.startsWith('fe80:') || normalized.startsWith('fc') || normalized.startsWith('fd')) {
      return true;
    }
    if (normalized.startsWith('::ffff:')) {
      return isPrivateOrBlockedIp(normalized.slice(7));
    }
    return false;
  }
  return true;
}

async function assertSafeExternalUrl(rawUrl: string): Promise<URL> {
  let parsed: URL;
  try {
    parsed = new URL(rawUrl);
  } catch {
    throw new Error('Please enter a valid http or https image URL.');
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    throw new Error('Only http and https image URLs are allowed.');
  }
  if (parsed.username || parsed.password) {
    throw new Error('Image URLs containing embedded credentials are not allowed.');
  }

  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (
    !host ||
    host === 'localhost' ||
    host.endsWith('.localhost') ||
    host.endsWith('.local') ||
    host.endsWith('.internal') ||
    host === 'metadata.google.internal'
  ) {
    throw new Error('Local or internal hostnames are not permitted.');
  }

  if (net.isIP(host)) {
    if (isPrivateOrBlockedIp(host)) {
      throw new Error('Private or reserved IP addresses are not permitted.');
    }
    return parsed;
  }

  const resolved = await dns.lookup(host, { all: true }).catch(() => []);
  if (!resolved || resolved.length === 0) {
    throw new Error('Could not resolve image host.');
  }
  for (const entry of resolved) {
    if (isPrivateOrBlockedIp(entry.address)) {
      throw new Error('Target image host resolves to a restricted network address.');
    }
  }
  return parsed;
}

// Health check
app.get('/api/health', (_req, res) => {
  res.json({ ok: true, service: 'pixelmind-ai' });
});

// 0. SSRF-hardened Image URL loader for Image URL workspace tab
app.post('/api/fetch-image-url', async (req, res) => {
  try {
    const rawUrl = typeof req.body?.url === 'string' ? req.body.url.trim() : '';
    if (!rawUrl || rawUrl.length > 2048) {
      return res.status(400).json({ error: 'Please provide a valid image URL.' });
    }

    let currentUrl = await assertSafeExternalUrl(rawUrl);
    let response: Response | null = null;

    for (let redirects = 0; redirects < 3; redirects++) {
      const candidate = await fetch(currentUrl.toString(), {
        method: 'GET',
        redirect: 'manual',
        signal: AbortSignal.timeout(10_000),
        headers: { Accept: 'image/jpeg,image/png,image/webp,image/*' },
      });

      if (candidate.status >= 300 && candidate.status < 400) {
        const location = candidate.headers.get('location');
        if (!location) {
          return res.status(400).json({ error: 'Redirect response missing target location.' });
        }
        const nextResolved = new URL(location, currentUrl);
        currentUrl = await assertSafeExternalUrl(nextResolved.toString());
        continue;
      }

      response = candidate;
      break;
    }

    if (!response || !response.ok) {
      return res.status(400).json({
        error: `Unable to fetch remote image (HTTP ${response?.status ?? 'error'}).`,
      });
    }

    const contentTypeRaw = (response.headers.get('content-type') || '').split(';')[0].trim().toLowerCase();
    const normalizedMime = contentTypeRaw === 'image/jpg' ? 'image/jpeg' : contentTypeRaw;
    if (!ALLOWED_MIME_TYPES.has(normalizedMime)) {
      return res.status(400).json({
        error: 'URL must point directly to a JPG, PNG, or WebP image.',
      });
    }

    const declaredLen = Number(response.headers.get('content-length') || 0);
    if (declaredLen > 10 * 1024 * 1024) {
      return res.status(400).json({ error: 'Remote image exceeds 10 MB size limit.' });
    }

    const arrayBuf = await response.arrayBuffer();
    if (arrayBuf.byteLength === 0 || arrayBuf.byteLength > 10 * 1024 * 1024) {
      return res.status(400).json({ error: 'Remote image must be under 10 MB.' });
    }

    const buffer = Buffer.from(arrayBuf);
    const base64Data = buffer.toString('base64');
    const urlBaseName = path.basename(currentUrl.pathname) || 'remote-image';
    return res.json({
      fileName: urlBaseName.slice(0, 80),
      mimeType: normalizedMime,
      dataUrl: `data:${normalizedMime};base64,${base64Data}`,
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Failed to load remote image URL.';
    return res.status(400).json({ error: msg });
  }
});

// 1a. Streaming Analyze & Generate Prompt (SSE)
app.post('/api/analyze-stream', async (req, res) => {
  const { imageBase64, mimeType, styleId, lengthMode, settings } = req.body ?? {};

  if (typeof imageBase64 !== 'string' || imageBase64.length < 32) {
    return res.status(400).json({ error: 'A valid compressed image payload is required.' });
  }
  if (imageBase64.length > MAX_BASE64_CHARS) {
    return res.status(400).json({ error: 'Image payload exceeds limit after compression.' });
  }
  if (typeof mimeType !== 'string' || !ALLOWED_MIME_TYPES.has(mimeType)) {
    return res.status(400).json({ error: 'Unsupported image MIME type. Use JPEG, PNG, or WebP.' });
  }

  const validStyle = typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : 'ultra-realistic';
  const validLength = lengthMode === 'short' ? 'short' : 'detailed';
  const cleanSettings = sanitizeSettings(settings);

  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  const abortController = new AbortController();
  const timeoutHandle = setTimeout(() => abortController.abort(), SERVER_TIMEOUT_MS);

  res.on('close', () => {
    if (!res.writableFinished && !res.writableEnded) {
      abortController.abort();
    }
  });

  const sendEvent = (event: string, payload: unknown) => {
    if (!res.writableEnded) {
      res.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`);
    }
  };

  try {
    let lastPreviewSent = '';
    const out = await analyzeImageAndGeneratePromptStream({
      imageBase64,
      mimeType,
      styleId: validStyle,
      lengthMode: validLength,
      settings: cleanSettings,
      signal: abortController.signal,
      onChunk: (accumulatedText, firstTokenMs) => {
        // Extract partial mainPrompt progressively as JSON streams in
        const match = accumulatedText.match(/"mainPrompt"\s*:\s*"((?:[^"\\]|\\.)*)/);
        if (match && match[1]) {
          const decoded = match[1]
            .replace(/\\n/g, '\n')
            .replace(/\\"/g, '"')
            .replace(/\\\\/g, '\\');
          if (decoded.length > lastPreviewSent.length + 10) {
            lastPreviewSent = decoded;
            sendEvent('partial', { mainPromptPreview: decoded, firstTokenMs });
          }
        }
      },
    });

    sendEvent('complete', {
      ...out.result,
      styleId: validStyle,
      createdAt: new Date().toISOString(),
      metrics: {
        firstTokenMs: out.firstTokenMs,
        geminiApiMs: out.geminiApiMs,
        cached: out.cached,
        model: out.model,
      },
    });
    res.end();
  } catch (err) {
    const mapped = mapGeminiError(err);
    sendEvent('error', { status: mapped.status, code: mapped.code, error: mapped.message });
    res.end();
  } finally {
    clearTimeout(timeoutHandle);
  }
});

// 1b. Non-streaming Analyze fallback endpoint
app.post('/api/analyze', async (req, res) => {
  const abortController = new AbortController();
  const timeoutHandle = setTimeout(() => abortController.abort(), SERVER_TIMEOUT_MS);
  try {
    const { imageBase64, mimeType, styleId, lengthMode, settings } = req.body ?? {};

    if (typeof imageBase64 !== 'string' || imageBase64.length < 32) {
      return res.status(400).json({ error: 'A valid compressed image payload is required.' });
    }
    if (imageBase64.length > MAX_BASE64_CHARS) {
      return res.status(400).json({ error: 'Image payload exceeds 6MB limit after compression.' });
    }
    if (typeof mimeType !== 'string' || !ALLOWED_MIME_TYPES.has(mimeType)) {
      return res.status(400).json({ error: 'Unsupported image MIME type. Use JPEG, PNG, or WebP.' });
    }
    const validStyle = typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : 'ultra-realistic';
    const validLength = lengthMode === 'short' ? 'short' : 'detailed';
    const cleanSettings = sanitizeSettings(settings);

    const result = await analyzeImageAndGeneratePrompt({
      imageBase64,
      mimeType,
      styleId: validStyle,
      lengthMode: validLength,
      settings: cleanSettings,
      signal: abortController.signal,
    });

    return res.json({
      ...result,
      styleId: validStyle,
      createdAt: new Date().toISOString(),
    });
  } catch (err) {
    const mapped = mapGeminiError(err);
    return res.status(mapped.status).json({ error: mapped.message, code: mapped.code });
  } finally {
    clearTimeout(timeoutHandle);
  }
});

// 1c. Streaming Text-to-Prompt Generation (SSE)
app.post('/api/text-to-prompt-stream', async (req, res) => {
  const { textInput, styleId, lengthMode, settings } = req.body ?? {};

  if (typeof textInput !== 'string' || textInput.trim().length < 4) {
    return res.status(400).json({ error: 'Please enter a creative concept (at least 4 characters).' });
  }
  if (textInput.length > 2500) {
    return res.status(400).json({ error: 'Text concept must be under 2,500 characters.' });
  }

  const validStyle = typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : 'ultra-realistic';
  const validLength = lengthMode === 'short' ? 'short' : 'detailed';
  const cleanSettings = sanitizeSettings(settings);

  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-cache, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  const abortController = new AbortController();
  const timeoutHandle = setTimeout(() => abortController.abort(), SERVER_TIMEOUT_MS);

  res.on('close', () => {
    if (!res.writableFinished && !res.writableEnded) {
      abortController.abort();
    }
  });

  const sendEvent = (event: string, payload: unknown) => {
    if (!res.writableEnded) {
      res.write(`event: ${event}\ndata: ${JSON.stringify(payload)}\n\n`);
    }
  };

  try {
    let lastPreviewSent = '';
    const out = await generatePromptFromTextStream({
      textInput: textInput.trim(),
      styleId: validStyle,
      lengthMode: validLength,
      settings: cleanSettings,
      signal: abortController.signal,
      onChunk: (accumulatedText, firstTokenMs) => {
        const match = accumulatedText.match(/"mainPrompt"\s*:\s*"((?:[^"\\]|\\.)*)/);
        if (match && match[1]) {
          const decoded = match[1]
            .replace(/\\n/g, '\n')
            .replace(/\\"/g, '"')
            .replace(/\\\\/g, '\\');
          if (decoded.length > lastPreviewSent.length + 10) {
            lastPreviewSent = decoded;
            sendEvent('partial', { mainPromptPreview: decoded, firstTokenMs });
          }
        }
      },
    });

    sendEvent('complete', {
      ...out.result,
      styleId: validStyle,
      createdAt: new Date().toISOString(),
      metrics: {
        firstTokenMs: out.firstTokenMs,
        geminiApiMs: out.geminiApiMs,
        cached: out.cached,
        model: out.model,
      },
    });
    res.end();
  } catch (err) {
    const mapped = mapGeminiError(err);
    sendEvent('error', { status: mapped.status, error: mapped.message });
    res.end();
  } finally {
    clearTimeout(timeoutHandle);
  }
});

// 2. Regenerate prompt suite from cached visual analysis (no duplicate image upload)
app.post('/api/regenerate', async (req, res) => {
  try {
    const { analysis, styleId, lengthMode } = req.body ?? {};

    if (!analysis || typeof analysis !== 'object') {
      return res.status(400).json({ error: 'Image analysis context is required.' });
    }
    const validStyle = typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : 'ultra-realistic';
    const validLength = lengthMode === 'short' ? 'short' : 'detailed';

    const prompts = await regeneratePromptForStyle({
      analysis,
      styleId: validStyle,
      lengthMode: validLength,
    });

    return res.json({ prompts, styleId: validStyle });
  } catch (err) {
    const mapped = mapGeminiError(err);
    return res.status(mapped.status).json({ error: mapped.message });
  }
});

// 3. Enhance, shorten, detail, or score an edited prompt
app.post('/api/enhance', async (req, res) => {
  try {
    const { currentPrompts, analysis, styleId, action } = req.body ?? {};

    if (!currentPrompts || typeof currentPrompts !== 'object') {
      return res.status(400).json({ error: 'Current prompt suite is required.' });
    }
    const allowedActions = new Set(['enhance', 'shorten', 'detailed', 'score']);
    if (typeof action !== 'string' || !allowedActions.has(action)) {
      return res.status(400).json({ error: 'Invalid prompt action.' });
    }
    const validStyle = typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : 'ultra-realistic';

    const prompts = await enhanceOrScorePrompt({
      currentPrompts,
      analysis: analysis && typeof analysis === 'object' ? analysis : undefined,
      styleId: validStyle,
      action: action as 'enhance' | 'shorten' | 'detailed' | 'score',
    });

    return res.json({ prompts });
  } catch (err) {
    const mapped = mapGeminiError(err);
    return res.status(mapped.status).json({ error: mapped.message });
  }
});

// 3b. Apply Advanced Prompt Editor parameters via Gemini AI
app.post('/api/apply-editor', async (req, res) => {
  try {
    const { currentPrompts, analysis, editorParams } = req.body ?? {};

    if (!currentPrompts || typeof currentPrompts !== 'object') {
      return res.status(400).json({ error: 'Current prompt suite is required.' });
    }
    if (!editorParams || typeof editorParams !== 'object') {
      return res.status(400).json({ error: 'Editor parameters are required.' });
    }

    const cleanField = (val: unknown, fallback: string) =>
      typeof val === 'string' && val.trim().length > 0 ? val.trim().slice(0, 600) : fallback;

    const validStyle =
      typeof editorParams.imageStyle === 'string' && editorParams.imageStyle in STYLE_GUIDANCE
        ? editorParams.imageStyle
        : 'ultra-realistic';

    const sanitizedParams = {
      lighting: cleanField(editorParams.lighting, 'Natural balanced studio lighting'),
      cameraAngle: cleanField(editorParams.cameraAngle, 'Eye-level'),
      cameraLens: cleanField(editorParams.cameraLens, '50mm prime f/2.0'),
      background: cleanField(editorParams.background, 'Clean contextual backdrop'),
      colorGrading: cleanField(editorParams.colorGrading, 'Balanced neutral contrast'),
      imageStyle: validStyle,
      composition: cleanField(editorParams.composition, 'Rule of thirds balanced framing'),
      realismLevel: cleanField(editorParams.realismLevel, 'Photorealistic'),
      environment: cleanField(editorParams.environment, 'Cohesive studio or natural scene'),
      mood: cleanField(editorParams.mood, 'Refined atmospheric tone'),
    };

    const prompts = await applyAdvancedEditorChanges({
      currentPrompts,
      analysis: analysis && typeof analysis === 'object' ? analysis : undefined,
      editorParams: sanitizedParams,
    });

    return res.json({ prompts, styleId: validStyle });
  } catch (err) {
    const mapped = mapGeminiError(err);
    return res.status(mapped.status).json({ error: mapped.message });
  }
});

// 4. Dedicated Negative Prompt Generator
app.post('/api/negative-prompt', async (req, res) => {
  try {
    const { mainPrompt, styleId, analysis } = req.body ?? {};

    if (typeof mainPrompt !== 'string' || mainPrompt.trim().length < 4) {
      return res.status(400).json({ error: 'A main prompt is required to generate a negative prompt.' });
    }
    const validStyle = typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : 'ultra-realistic';

    const result = await generateNegativePrompt({
      mainPrompt: mainPrompt.slice(0, 4000),
      styleId: validStyle,
      analysis: analysis && typeof analysis === 'object' ? analysis : undefined,
    });

    return res.json(result);
  } catch (err) {
    const mapped = mapGeminiError(err);
    return res.status(mapped.status).json({ error: mapped.message });
  }
});

// 5. AI Creative Prompt Assistant Chat
app.post('/api/chat', async (req, res) => {
  try {
    const { messages, analysis, currentPrompts, styleId } = req.body ?? {};

    if (!Array.isArray(messages) || messages.length === 0) {
      return res.status(400).json({ error: 'At least one chat message is required.' });
    }

    const sanitizedMessages = messages
      .filter(
        (m): m is { role: 'user' | 'assistant'; content: string } =>
          Boolean(m) &&
          (m.role === 'user' || m.role === 'assistant') &&
          typeof m.content === 'string' &&
          m.content.trim().length > 0
      )
      .slice(-12)
      .map((m) => ({ role: m.role, content: m.content.slice(0, 2000) }));

    if (sanitizedMessages.length === 0) {
      return res.status(400).json({ error: 'Valid message text is required.' });
    }

    const result = await chatWithPromptAssistant({
      messages: sanitizedMessages,
      analysis: analysis && typeof analysis === 'object' ? analysis : null,
      currentPrompts: currentPrompts && typeof currentPrompts === 'object' ? currentPrompts : null,
      styleId: typeof styleId === 'string' && styleId in STYLE_GUIDANCE ? styleId : undefined,
    });

    return res.json(result);
  } catch (err) {
    const mapped = mapGeminiError(err);
    return res.status(mapped.status).json({ error: mapped.message });
  }
});

// 6. AI Creation Studio — Free Real AI Image Generation (Hugging Face Spaces)
app.post('/api/creation/generate-image', async (req, res) => {
  const abortController = new AbortController();
  const timeoutHandle = setTimeout(() => abortController.abort(), 100_000);

  res.on('close', () => {
    if (!res.writableEnded && !res.writableFinished) {
      abortController.abort();
    }
  });

  try {
    const { prompt, styleId, aspectRatio, model, resolution } = req.body ?? {};

    if (typeof prompt !== 'string' || prompt.trim().length < 3) {
      return res.status(400).json({ error: 'Please enter an image prompt (at least 3 characters).' });
    }
    if (prompt.length > 2500) {
      return res.status(400).json({ error: 'Image prompt must be under 2,500 characters.' });
    }

    const validStyle =
      typeof styleId === 'string' && styleId in CREATION_STYLES ? styleId : 'photorealistic';
    const validAspect =
      typeof aspectRatio === 'string' && ALLOWED_CREATION_ASPECT_RATIOS.has(aspectRatio)
        ? aspectRatio
        : '1:1';
    const validModel =
      typeof model === 'string' && model in CREATION_IMAGE_MODELS
        ? (model as keyof typeof CREATION_IMAGE_MODELS)
        : 'flux-1-schnell';
    const validResolution =
      typeof resolution === 'string' && ALLOWED_IMAGE_RESOLUTIONS.has(resolution)
        ? (resolution as 'standard' | 'hd')
        : 'standard';

    const generated = await generateCreationImage({
      prompt: prompt.trim(),
      styleId: validStyle,
      aspectRatio: validAspect,
      model: validModel,
      resolution: validResolution,
      clientSignal: abortController.signal,
    });

    return res.json(generated);
  } catch (err) {
    const mapped = mapCreationError(err);
    return res.status(mapped.status).json({ error: mapped.message, code: mapped.code });
  } finally {
    clearTimeout(timeoutHandle);
  }
});

app.post('/api/creation/generate-image/cancel', (_req, res) => {
  const cancelled = cancelActiveImageGeneration();
  return res.json({ cancelled });
});

// 7. AI Creation Studio — Free Real AI Video Generation (Text-to-Video & Image-to-Video)
app.post('/api/creation/generate-video', async (req, res) => {
  try {
    const {
      mode,
      prompt,
      sourceMediaId,
      imageBase64,
      mimeType,
      aspectRatio,
      duration,
      model,
    } = req.body ?? {};

    const validMode =
      typeof mode === 'string' && ALLOWED_VIDEO_MODES.has(mode)
        ? (mode as 'text-to-video' | 'image-to-video')
        : sourceMediaId || imageBase64
          ? 'image-to-video'
          : 'text-to-video';

    if (typeof prompt !== 'string' || prompt.trim().length < 3) {
      return res.status(400).json({ error: 'Please enter a video prompt (at least 3 characters).' });
    }
    if (prompt.length > 2500) {
      return res.status(400).json({ error: 'Video prompt must be under 2,500 characters.' });
    }
    if (validMode === 'image-to-video' && !sourceMediaId && (!imageBase64 || typeof imageBase64 !== 'string')) {
      return res.status(400).json({
        error: 'Please upload an image or click "Use Image for Video" first for Image-to-Video mode.',
      });
    }
    if (typeof imageBase64 === 'string' && imageBase64.length > MAX_BASE64_CHARS) {
      return res.status(400).json({ error: 'Source image exceeds upload size limit.' });
    }
    if (mimeType && (typeof mimeType !== 'string' || !ALLOWED_MIME_TYPES.has(mimeType))) {
      return res.status(400).json({ error: 'Unsupported source image type. Use JPEG, PNG, or WebP.' });
    }

    const validAspect =
      typeof aspectRatio === 'string' && ALLOWED_VIDEO_ASPECT_RATIOS.has(aspectRatio)
        ? aspectRatio
        : '16:9';
    const validDuration =
      typeof duration === 'string' && ALLOWED_VIDEO_DURATIONS.has(duration) ? duration : '2s';
    const validModel =
      typeof model === 'string' && model in CREATION_VIDEO_MODELS
        ? (model as keyof typeof CREATION_VIDEO_MODELS)
        : 'ltx-video-distilled';

    const job = await startCreationVideoJob({
      mode: validMode,
      prompt: prompt.trim(),
      sourceMediaId: typeof sourceMediaId === 'string' ? sourceMediaId : undefined,
      imageBase64: typeof imageBase64 === 'string' ? imageBase64 : undefined,
      mimeType: typeof mimeType === 'string' ? mimeType : undefined,
      aspectRatio: validAspect,
      duration: validDuration,
      model: validModel,
    });

    return res.status(202).json({
      jobId: job.jobId,
      mode: job.mode,
      status: job.status,
      model: job.model,
      aspectRatio: job.aspectRatio,
      duration: job.duration,
      resolution: job.resolution,
      mediaId: job.mediaId,
      mediaUrl: job.mediaUrl,
      mimeType: job.mimeType,
      sizeBytes: job.sizeBytes,
      error: job.error,
      errorCode: job.errorCode,
      createdAt: new Date(job.createdAt).toISOString(),
    });
  } catch (err) {
    const mapped = mapCreationError(err);
    return res.status(mapped.status).json({ error: mapped.message, code: mapped.code });
  }
});

app.get('/api/creation/video-jobs/:jobId', async (req, res) => {
  try {
    const job = await pollCreationVideoJob(req.params.jobId);
    if (!job) {
      return res.status(404).json({ error: 'Video generation job not found or expired.' });
    }
    return res.json({
      jobId: job.jobId,
      mode: job.mode,
      status: job.status,
      model: job.model,
      aspectRatio: job.aspectRatio,
      duration: job.duration,
      resolution: job.resolution,
      elapsedMs: Math.max(0, Date.now() - job.createdAt),
      mediaId: job.mediaId,
      mediaUrl: job.mediaUrl,
      mimeType: job.mimeType,
      sizeBytes: job.sizeBytes,
      error: job.error,
      errorCode: job.errorCode,
      createdAt: new Date(job.createdAt).toISOString(),
    });
  } catch (err) {
    const mapped = mapCreationError(err);
    return res.status(mapped.status).json({ error: mapped.message, code: mapped.code });
  }
});

app.post('/api/creation/video-jobs/:jobId/cancel', async (req, res) => {
  const job = await cancelCreationVideoJob(req.params.jobId);
  if (!job) {
    return res.status(404).json({ error: 'Video generation job not found.' });
  }
  return res.json({ jobId: job.jobId, status: job.status });
});

// 8. AI Creation Studio — Binary Media Stream (Range support for MP4 scrubbing) & Temp Cleanup
app.get('/api/creation/media/:id', (req, res) => {
  const entry = getTempMedia(req.params.id);
  if (!entry) {
    return res.status(404).json({ error: 'Generated media not found or expired.' });
  }

  const total = entry.sizeBytes;
  res.setHeader('Content-Type', entry.mimeType);
  res.setHeader('Accept-Ranges', 'bytes');
  res.setHeader('Cache-Control', 'private, max-age=1200');
  if (req.query.download === '1') {
    res.setHeader('Content-Disposition', `attachment; filename="${entry.filename}"`);
  }

  const rangeHeader = req.headers.range;
  if (rangeHeader && typeof rangeHeader === 'string') {
    const match = rangeHeader.match(/bytes=(\d*)-(\d*)/);
    if (match) {
      const start = match[1] ? Number(match[1]) : 0;
      const end = match[2] ? Math.min(total - 1, Number(match[2])) : total - 1;
      if (start >= 0 && start <= end && end < total) {
        const chunk = entry.buffer.subarray(start, end + 1);
        res.status(206);
        res.setHeader('Content-Range', `bytes ${start}-${end}/${total}`);
        res.setHeader('Content-Length', chunk.byteLength);
        return res.end(chunk);
      }
    }
  }

  res.setHeader('Content-Length', total);
  return res.end(entry.buffer);
});

app.delete('/api/creation/temp', (_req, res) => {
  const cleared = clearAllTempCreationState();
  return res.json({ ok: true, ...cleared });
});

async function setupFrontendAndStart() {
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd && !process.env.VERCEL) {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(process.cwd(), 'dist');
    if (fs.existsSync(distPath)) {
      app.use(express.static(distPath));
      app.get('*', (_req, res) => {
        res.sendFile(path.join(distPath, 'index.html'));
      });
    }
  }

  if (!process.env.VERCEL) {
    app.listen(PORT, '0.0.0.0', () => {
      console.log(`PIXELMIND AI server running on http://0.0.0.0:${PORT}`);
    });
  }
}

setupFrontendAndStart().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});

export default app;
