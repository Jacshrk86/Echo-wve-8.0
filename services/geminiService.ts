import { GoogleGenAI, Modality } from "@google/genai";

const MAX_RETRIES = 3;

// Helper to wait for a specified amount of time.
const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

export async function generateSpeech(
  text: string, 
  voiceName: string, 
  language: string
): Promise<string> {
  if (!process.env.API_KEY) {
    throw new Error("API_KEY environment variable not set");
  }

  const ai = new GoogleGenAI({ apiKey: process.env.API_KEY });

  for (let attempt = 1; attempt <= MAX_RETRIES; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model: "gemini-2.5-flash-preview-tts",
        contents: [{ parts: [{ text: text }] }],
        config: {
          responseModalities: [Modality.AUDIO],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: { voiceName: voiceName },
            },
            languageCode: language,
          },
        },
      });

      const candidate = response.candidates?.[0];
      const base64Audio = candidate?.content?.parts?.[0]?.inlineData?.data;

      if (base64Audio) {
        return base64Audio;
      } 
      
      // If no audio, check for a specific safety reason first.
      if (candidate?.finishReason === 'SAFETY') {
        throw new Error("Speech generation failed because the input was flagged for safety reasons. Please modify your text and try again.");
      } 
      
      // Otherwise, it's a different kind of failure.
      throw new Error(`No audio data received from the API. The model finished with reason: ${candidate?.finishReason || 'Unknown'}.`);

    } catch (error) {
      console.error(`Error generating speech (attempt ${attempt}/${MAX_RETRIES}):`, error);
      const errorMessage = error instanceof Error ? error.message : String(error);
      const lowerCaseErrorMessage = errorMessage.toLowerCase();

      // --- Non-retriable errors: throw immediately ---

      // Invalid API Key
      if (lowerCaseErrorMessage.includes('api key not valid')) {
        throw new Error("Your API Key is not valid. Please check your configuration.");
      }

      // Voice or Language not supported
      if (lowerCaseErrorMessage.includes('not supported for the provided language')) {
        throw new Error("The selected voice is not available for the chosen language. Please select a different voice or language.");
      }
      if (lowerCaseErrorMessage.includes('unsupported language code')) {
        throw new Error("The selected language is not supported by the model.");
      }

      // Invalid SSML
      if (lowerCaseErrorMessage.includes('invalid ssml')) {
        throw new Error("Invalid SSML markup detected. Please check your syntax for issues like unclosed tags or invalid attributes.");
      }

      // General invalid argument (400)
      if (lowerCaseErrorMessage.includes('invalid argument')) {
        throw new Error("Invalid request. Please check your input text for unsupported characters or formatting.");
      }

      // Custom errors from the try block (safety, no data, etc.)
      if (lowerCaseErrorMessage.includes("safety reasons") || lowerCaseErrorMessage.includes("no audio data received")) {
         throw error;
      }


      // --- Retriable errors: wait and retry, or fail if out of retries ---

      if (attempt === MAX_RETRIES) {
        if (lowerCaseErrorMessage.includes('429') || lowerCaseErrorMessage.includes('resource_exhausted') || lowerCaseErrorMessage.includes('quota')) {
            throw new Error("API rate limit or quota has been exceeded. Please wait and try again later, or check your billing status.");
        }
        throw new Error("The server failed to generate speech after multiple attempts. Please wait a moment and try again.");
      }

      // If it's a retriable error (rate limit, server error), calculate delay and wait.
      if (lowerCaseErrorMessage.includes('429') || lowerCaseErrorMessage.includes('resource_exhausted') || lowerCaseErrorMessage.includes('quota') || errorMessage.startsWith('5')) {
        // Start with exponential backoff.
        let delayMs = 1500 * Math.pow(2, attempt); 
        
        // Try to parse a specific delay from the error message.
        try {
          const jsonStartIndex = errorMessage.indexOf('{');
          if (jsonStartIndex > -1) {
              const errorJsonString = errorMessage.substring(jsonStartIndex);
              const errorJson = JSON.parse(errorJsonString);
              const retryInfo = errorJson?.error?.details?.find(
                (d: any) => d['@type'] === 'type.googleapis.com/google.rpc.RetryInfo'
              );
              if (retryInfo?.retryDelay) {
                const seconds = parseInt(retryInfo.retryDelay.replace('s', ''), 10);
                if (!isNaN(seconds)) {
                  delayMs = seconds * 1000 + 500; // Use API-suggested delay + buffer
                }
              }
          }
        } catch (e) {
          console.warn("Could not parse specific retry delay from error. Using default backoff.", e);
        }
        
        console.log(`Retriable error occurred. Retrying in ${delayMs / 1000} seconds...`);
        await sleep(delayMs);
      } else {
        // If it's an unknown error that wasn't caught as non-retriable, throw it.
        throw new Error(`An unexpected error occurred: ${errorMessage}`);
      }
    }
  }
  
  // This should not be reachable.
  throw new Error("Failed to generate speech. An unknown issue occurred within the request loop.");
}