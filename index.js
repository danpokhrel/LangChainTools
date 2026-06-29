import 'dotenv/config';
import * as z from 'zod';
import { tool } from '@langchain/core/tools';
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage, ToolMessage } from '@langchain/core/messages';

// Define Model
const model = new ChatOpenAI({
    configuration: {
        baseURL: "https://api.bayleaf.dev/v1",
    },
    model: "openrouter:z-ai/glm-5.2",
    //model: "openrouter:inception/mercury-2",
    apiKey: process.env.BAYLEAF_API_KEY,
});

// Define Tools

const FahrenheitToCelsius = tool(
    async ({ fahrenheit }, config) => {
        console.log(`[tool called] FahrenheitToCelsius(${fahrenheit})`);
        return String((fahrenheit - 32) * (5 / 9));
    },
    {
        name: 'FahrenheitToCelsius',
        description: 'Converts Fahrenheit to Celsius.',
        schema: z.object({
            fahrenheit: z.number().describe('Temperature in Fahrenheit')
        }),
    }
);

const weatherComfortScore = tool(
    async ({ temp, wind, humidity, precipitation, uvIndex, airQuality }, config) => {
        console.log(`[tool called] weatherComfortScore(${temp}, ${wind}, ${humidity}, ${precipitation}, ${uvIndex}, ${airQuality})`);
        return String(
            (1 / Math.max(Math.abs(temp - 20), 2)) * 200 + (1 / Math.max(wind, 5)) * 400 + (1 / Math.max(humidity, 10)) * 500 + (1 / Math.max(precipitation, 1)) * 100 + (1 / Math.max(uvIndex, 0.1)) * 20 + (1 / Math.max(airQuality, 30)) * 2000
        );
    },
    {
        name: "weatherComfortScore",
        description: 'Finds how comfortable the weather is. Returns a score (higher is better). The formula for the score is: (1 / max(abs(temp - 20), 2)) * 200 + (1 / max(wind, 5)) * 400 + (1 / max(humidity, 10)) * 500 + (1 / max(precipitation, 1)) * 100 + (1 / max(uvIndex, 0.1)) * 20 + (1 / max(airQuality, 30)) * 2000',
        schema: z.object({
            temp: z.number().describe('Temperature (Celsius)'),
            wind: z.number().describe('Wind Speed (mph)'),
            humidity: z.number().describe('Humidity (%)'),
            precipitation: z.number().describe('Percipitation (mm)'),
            uvIndex: z.number().describe('UV Index'),
            airQuality: z.number().describe('Air Quality Index'),
        })
    }
)

const getWeather = tool(
    async ({ latitude, longitude }, config) => {
        // config.writer lets you send real-time progress to the stream
        if (config?.writer) config.writer(`🌍 Fetching weather for (${latitude}, ${longitude})...\n`);

        const forecastUrl = `https://api.open-meteo.com/v1/forecast?latitude=${latitude}&longitude=${longitude}` +
            `&current=temperature_2m,wind_speed_10m,relative_humidity_2m,precipitation,uv_index` +
            `&temperature_unit=fahrenheit`;
        const airQualityUrl = `https://air-quality-api.open-meteo.com/v1/air-quality?latitude=${latitude}&longitude=${longitude}` +
            `&current=us_aqi`;

        const [forecastRes, airRes] = await Promise.all([
            fetch(forecastUrl),
            fetch(airQualityUrl),
        ]);
        const forecast = await forecastRes.json();
        const air = await airRes.json();

        if (config?.writer) config.writer(`✅ Weather data received.\n`);

        const c = forecast.current;
        const aqi = air.current?.us_aqi;
        const result = [
            `Temperature: ${c.temperature_2m}°F`,
            `Wind: ${c.wind_speed_10m} mph`,
            `Humidity: ${c.relative_humidity_2m}%`,
            `Precipitation: ${c.precipitation} mm`,
            `UV index: ${c.uv_index}`,
            `Air quality (US AQI): ${aqi ?? 'unavailable'}`,
        ].join(', ');
        return result;
    },
    {
        name: 'getWeather',
        description: 'Get the current temperature, wind speed, humidity, precipitation, UV index, and US AQI air quality for a location.',
        schema: z.object({
            latitude: z.number().describe('Latitude'),
            longitude: z.number().describe('Longitude'),
        }),
    }
);

const geocodeCity = tool(
    async ({ city }, config) => {
        console.log(`[tool called] geocodeCity(${city})`);
        if (config?.writer) config.writer(`🌍 Geocoding "${city}"...\n`);

        const url = `https://nominatim.openstreetmap.org/search?q=${encodeURIComponent(city)}&format=json&limit=1`;
        const res = await fetch(url, {
            headers: { 'User-Agent': 'educational project' },
        });
        const data = await res.json();

        if (!data || data.length === 0) {
            return `No coordinates found for "${city}".`;
        }

        const { lat, lon, display_name } = data[0];
        if (config?.writer) config.writer(`✅ Found ${display_name}.\n`);

        return `Latitude: ${lat}, Longitude: ${lon} (${display_name})`;
    },
    {
        name: 'geocodeCity',
        description: 'Finds the latitude and longitude of a city or place by name using the Nominatim (OpenStreetMap) geocoding API.',
        schema: z.object({
            city: z.string().describe('Name of the city or place to geocode'),
        }),
    }
);

const tools = { FahrenheitToCelsius, getWeather, weatherComfortScore, geocodeCity };
const modelWithTools = model.bindTools([FahrenheitToCelsius, getWeather, weatherComfortScore, geocodeCity]);

// --- Send a message that should trigger the tool ---
const messages = [new HumanMessage('Find the CA city near the Bay Area that has the most comfortable weather.')];

let finalResponse = "";
while (true) {
    const eventStream = await modelWithTools.streamEvents(messages, { version: 'v2' });

    let response = null;
    process.stdout.write('\n');
    for await (const event of eventStream) {
        if (event.event === "on_chat_model_stream") {
            const chunk = event.data?.chunk?.content;
            if (chunk) process.stdout.write(chunk);
        } else if (event.event === "on_chat_model_end") {
            // The fully-assembled AIMessage (with tool_calls if any)
            response = event.data?.output;
        }
    }
    console.log("\n");

    if (!response) break;

    if (response.tool_calls?.length <= 0) {
        break;
    }

    console.log('Tool calls requested:', response.tool_calls);
    messages.push(response);  // add AI's tool-call message to history

    // --- Execute the tool call(s) the model requested ---

    for (const toolCall of response.tool_calls) {
        const result = await tools[toolCall.name].invoke(toolCall, {
            writer: (s) => process.stdout.write(s),
        });
        messages.push(result);
    }
}