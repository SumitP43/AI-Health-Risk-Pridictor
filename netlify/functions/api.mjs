export default async (req) => {
  return new Response(
    JSON.stringify({ message: "Welcome to the AI Health Risk Predictor!" }),
    {
      status: 200,
      headers: { "Content-Type": "application/json" },
    }
  );
};

export const config = {
  path: "/api",
};
