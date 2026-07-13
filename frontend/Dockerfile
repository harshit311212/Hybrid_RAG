FROM node:18-alpine AS builder

WORKDIR /app
COPY package.json ./
# Since we manually created files and might not have package-lock.json, just install dependencies.
RUN npm install

COPY . .
RUN npm run build

FROM nginx:alpine
# Copy built files from the builder stage
COPY --from=builder /app/dist /usr/share/nginx/html

# Expose port 80
EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]
