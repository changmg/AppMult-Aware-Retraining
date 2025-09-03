module mult_6x6_seq(clk, in, w, out);


parameter widthIn = 6;
parameter widthW = 6;


input clk;
input [widthIn - 1: 0] in;
input [widthW - 1: 0] w;
output reg [widthIn + widthW - 1: 0] out;


reg [widthIn - 1: 0] in_reg;
reg [widthW - 1: 0] w_reg;
reg [widthIn + widthW - 1: 0] out_reg;


Mult_6_6 Mult_6_6(
    .IN1(in_reg),
    .IN2(w_reg),
    .Out(out_reg)
);


always @(posedge clk)
begin
    in_reg <= in;
    w_reg <= w;
    out <= out_reg;
end


endmodule
